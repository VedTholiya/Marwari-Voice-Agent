"""
Gradio 6.x Live Demo UI for the Marwari Farmer Voice Agent MVP.

Displays the complete transparent two-step pipeline:
  Audio / Noisy Text -> Whisper ASR -> `<tool_call>` -> Simulated Agri Tool -> `<reply>` -> Opt-in TTS
along with schema validation, enforced deterministic grounding, and per-stage latency telemetry.

Important notes:
  - Agricultural lookup responses come from the deterministic snapshot (`SNAPSHOT_DATE`), NOT live APIs.
  - External Microsoft `edge-tts` is strictly opt-in (unchecked by default).
  - Live Gemma-3-4B weights require a GPU (~11.5 GB VRAM BF16) or ~17 GB CPU RAM; pass `--adapter ''`
    for zero-shot base Gemma-3-4B before Phase P3a adapters are published.

Usage:
  # Instant offline CPU preview (zero model downloads):
  .venv/bin/python -m src.demo.app --mock

  # Live fine-tuned Whisper + Gemma-3-4B Noisy-ASR-SFT (GPU recommended):
  .venv/bin/python -m src.demo.app \
      --whisper-model Ved-iitm/whisper-v3-turbo-marwari-vaani \
      --adapter Ved-iitm/gemma-3-4b-marwari-noisy-sft
"""

from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import gradio as gr

from src.demo.agent_pipeline import (
    DEFAULT_SLM_ADAPTER_ID,
    DEFAULT_SLM_BASE_ID,
    DEFAULT_TTS_VOICE,
    DEFAULT_WHISPER_MODEL_ID,
    AgentTurnTrace,
    MarwariVoiceAgent,
    build_agent,
)
from src.evals.tools_mock import SNAPSHOT_DATE

# 6 demo examples covering all 6 locked intents (strictly disjoint from Gold-100 prompts)
DEMO_EXAMPLES: List[Tuple[str, str]] = [
    ("Mandi Price (Noisy ASR)", "आज ना गोर मंडी में जी रा रो भाओ कतरो है सा"),
    ("Weather Forecast", "काले सवेरे जोधपुर जिला में बारिश आवसी के नहीं?"),
    ("Govt Scheme", "पीएम कुसुम सोलर पंप योजना में किसान ने कतरी सब्सिडी मिलै है?"),
    ("Crop Advisory", "म्हारी गेहूं री फसल में खाद कतरी डालणी चाहिजे?"),
    ("Clarify (Missing Crop)", "बीकानेर मंडी रो आज रो ताजा भाव बताओ सा।"),
    ("Out of Scope", "भाई आज भारत रो क्रिकेट मैच कद शुरू होसी?"),
]

TTS_VOICE_CHOICES: List[Tuple[str, str]] = [
    ("Hindi Male (Madhur)", "hi-IN-MadhurNeural"),
    ("Hindi Female (Swara)", "hi-IN-SwaraNeural"),
]


def format_diagnostics_md(trace: AgentTurnTrace) -> str:
    schema_badge = "PASS" if trace.schema_valid else f"FAIL ({trace.schema_error})"
    if trace.grounding_status == "pass":
        ground_badge = "PASS"
    elif trace.grounding_status == "fail":
        ground_badge = f"FAIL - WITHHELD ({', '.join(trace.grounding_errors)})"
    else:
        reason = f" ({', '.join(trace.grounding_errors)})" if trace.grounding_errors else ""
        ground_badge = f"NOT APPLICABLE{reason}"

    fallback_note = "Yes (safe fallback)" if trace.fallback_used else "No"
    word_flag = " (exceeded <40 limit)" if trace.word_limit_exceeded else ""
    tts_note = trace.tts_warning if trace.tts_warning else ("OK (external edge-tts)" if trace.tts_audio_path else "Off / Local only")
    rows = [
        "| Check / Stage | Value |",
        "|---|---|",
        f"| **Data Provenance** | `{trace.data_source}` (simulated snapshot, not live API) |",
        f"| **Intent** | `{trace.intent or 'none'}` |",
        f"| **Schema Validation** | {schema_badge} |",
        f"| **Grounding Gate** | {ground_badge} |",
        f"| **Fallback Used** | {fallback_note} |",
        f"| **Transcript SFR / Reply Words** | `{trace.transcript_sfr:.1%}` / `{trace.reply_word_count}` words{word_flag} |",
        f"| **TTS Status** | {tts_note} |",
        f"| **Latency (ms)** | ASR `{trace.asr_ms}` \\| Turn 1 `{trace.slm_turn1_ms}` \\| Tool `{trace.tool_ms}` \\| Turn 2 `{trace.slm_turn2_ms}` \\| TTS `{trace.tts_ms}` \\| **Total `{trace.total_ms}`** |",
    ]
    if trace.nbest_agreement is not None:
        uniq_hyps = list(dict.fromkeys(h for h in trace.nbest_hypotheses if h))
        if trace.nbest_abstained:
            status_str = "ABSTAINED -> clarify"
        elif len(trace.nbest_hypotheses) > 1 and len(uniq_hyps) <= 1:
            status_str = "PASSED (1 unique beam; agreement uninformative)"
        else:
            status_str = "PASSED consensus"
        rows.append(
            f"| **5-Best Abstention (theta=0.75)** | {status_str} (agreement `{trace.nbest_agreement:.2f}`, `{len(uniq_hyps)}` unique beams) |"
        )
        if uniq_hyps:
            preview = " / ".join(uniq_hyps[:5]).replace("|", "\\|")
            rows.append(f"| **5-Best Hypotheses** | `{preview}` |")
    if trace.rejected_reply_text:
        rows.append(f"| **Withheld Draft** | `{trace.rejected_reply_text}` |")
    return "\n".join(rows)


_TRACE_LOG_LOCK = threading.Lock()


def append_trace_jsonl(
    log_path: Union[str, Path],
    trace: AgentTurnTrace,
    mode_label: str = "",
    input_kind: str = "text",
) -> None:
    """Append one compact text-only trace record (never raw audio) to a local JSONL file."""
    path = Path(log_path)
    record = {
        "ts_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode_label,
        "input_kind": input_kind,
        **trace.to_dict(),
    }
    # Never persist transient temp TTS file paths in long-lived logs
    record.pop("tts_audio_path", None)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _TRACE_LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)


def handle_agent_request(
    agent: MarwariVoiceAgent,
    audio_path: Optional[str],
    text_input: str,
    enable_tts: bool,
    tts_voice: str,
    trace_log_path: Optional[Union[str, Path]] = None,
    mode_label: str = "",
    enable_nbest_abstention: bool = False,
) -> Tuple[str, str, Optional[str], Dict[str, Any], Dict[str, Any], str]:
    """
    Request-isolated Gradio callback returning:
    `(transcript, reply, tts_audio, tool_call, tool_result, diagnostics_md)`.
    Never mutates shared backend state and never leaks stale outputs on failure.
    """
    cleaned_text = (text_input or "").strip()
    voice_arg = (tts_voice or "").strip() or None
    input_kind = "audio" if audio_path else "text"

    try:
        if audio_path:
            trace = agent.run_audio(
                audio_path,
                synthesize_audio=bool(enable_tts),
                tts_voice=voice_arg,
                enable_nbest_abstention=bool(enable_nbest_abstention),
            )
        elif cleaned_text:
            trace = agent.run_text(
                cleaned_text,
                synthesize_audio=bool(enable_tts),
                tts_voice=voice_arg,
            )
        else:
            return (
                "",
                "कृपया बोलकर रिकॉर्ड करें या नीचे अपना सवाल लिखें।",
                None,
                {},
                {"status": "idle"},
                "Provide either microphone/uploaded audio (<=30s) or a Devanagari query.",
            )
    except Exception as exc:
        return (
            "",
            "माफ करजो सा, ऑडियो या सवाल प्रोसेस करण में दिक्कत आई। कृपया साफ आवाज में दोबारा कोशिश करो सा।",
            None,
            {},
            {"status": "error", "error": f"{type(exc).__name__}: {exc}"},
            f"**Request Error:** `{type(exc).__name__}: {exc}`",
        )

    if trace_log_path:
        try:
            append_trace_jsonl(trace_log_path, trace, mode_label=mode_label, input_kind=input_kind)
        except (OSError, ValueError, TypeError):
            pass

    if trace.tool_result is not None:
        tool_result_display = trace.tool_result
    elif not trace.schema_valid:
        tool_result_display = {"status": "tool_not_run", "reason": trace.schema_error or "schema_error"}
    else:
        tool_result_display = {"status": "no_tool_needed"}

    return (
        trace.transcript,
        trace.reply_text,
        trace.tts_audio_path,
        trace.tool_call or {},
        tool_result_display,
        format_diagnostics_md(trace),
    )


def build_demo(
    agent: MarwariVoiceAgent,
    mode_label: str = "Mock Offline CPU Preview",
    default_tts_voice: str = DEFAULT_TTS_VOICE,
    trace_log_path: Optional[Union[str, Path]] = None,
) -> gr.Blocks:
    """Construct Gradio 6.x Blocks interface with auto cache cleanup and simulated-data disclosure."""
    voice_choices = list(TTS_VOICE_CHOICES)
    if default_tts_voice and all(v != default_tts_voice for _, v in voice_choices):
        voice_choices.append((default_tts_voice, default_tts_voice))

    with gr.Blocks(title="Marwari Farmer Voice Agent", delete_cache=(1800, 1800)) as demo:
        slm_name = getattr(agent.slm, "base_model_id", None) or "SLM"
        log_banner = f" | **Session Log:** Text traces saved locally (`{Path(trace_log_path).name}`, no audio)" if trace_log_path else ""
        gr.Markdown(
            f"# Marwari Farmer Voice Agent (MVP)\n"
            f"**Mode:** `{mode_label}` | **Agri Data:** Simulated Rajasthan snapshot (`{SNAPSHOT_DATE}`, **not live mandi/IMD APIs**){log_banner}\n\n"
            f"**Pipeline:** `Whisper-v3-turbo -> {slm_name} Turn 1 <tool_call> -> Simulated Agri Tool -> Turn 2 <reply> -> Enforced Grounding Gate -> Opt-in TTS`"
        )

        with gr.Row():
            with gr.Column(scale=5):
                audio_in = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    format="wav",
                    label="1. Speak or Upload Marwari Audio (auto WAV, max 30s)",
                )
                text_in = gr.Textbox(
                    lines=2,
                    label="Or Type / Paste Noisy ASR Transcript (Devanagari)",
                    placeholder="उदाहरण: आज ना गोर मंडी में जी रा रो भाओ कतरो है सा",
                )
                with gr.Row():
                    tts_toggle = gr.Checkbox(
                        value=False,
                        label="Speak Reply via External edge-tts (sends reply text to Microsoft)",
                    )
                    voice_picker = gr.Dropdown(
                        choices=voice_choices,
                        value=default_tts_voice,
                        label="TTS Voice",
                    )
                nbest_toggle = gr.Checkbox(
                    value=False,
                    label="Safety Mode: Whisper 5-Best Abstention (theta=0.75, audio only; on Arm D cuts wrong actions -46.2% at 75% Gold-100 coverage)",
                )
                with gr.Row():
                    run_btn = gr.Button("Ask Voice Agent", variant="primary")
                    clear_btn = gr.Button("Clear", variant="secondary")

                gr.Markdown("### Quick Test Queries (6 Locked Intents)")
                with gr.Row():
                    for label, query in DEMO_EXAMPLES[:3]:
                        ex_btn = gr.Button(label, size="sm")
                        ex_btn.click(fn=lambda q=query: (None, q), inputs=None, outputs=[audio_in, text_in])
                with gr.Row():
                    for label, query in DEMO_EXAMPLES[3:]:
                        ex_btn = gr.Button(label, size="sm")
                        ex_btn.click(fn=lambda q=query: (None, q), inputs=None, outputs=[audio_in, text_in])

            with gr.Column(scale=6):
                transcript_out = gr.Textbox(label="ASR Transcript (Devanagari)", interactive=False)
                reply_out = gr.Textbox(label="Agent Reply (target <40 words, grounding-gated)", lines=3, interactive=False)
                audio_out = gr.Audio(label="Spoken Reply (Opt-in TTS)", type="filepath", autoplay=False)
                diag_out = gr.Markdown(label="Verification & Latency")

                with gr.Accordion("Inspect Two-Step Tool Execution (<tool_call> & <tool_result>)", open=True):
                    with gr.Row():
                        tool_call_out = gr.JSON(label="Turn 1: <tool_call>")
                        tool_result_out = gr.JSON(label="Simulated Tool: <tool_result>")

        def _on_submit(audio_path: Optional[str], text: str, use_tts: bool, voice: str, use_nbest: bool):
            return handle_agent_request(
                agent,
                audio_path,
                text,
                use_tts,
                voice,
                trace_log_path=trace_log_path,
                mode_label=mode_label,
                enable_nbest_abstention=use_nbest,
            )

        def _on_clear():
            return None, "", "", "", None, {}, {}, ""

        run_btn.click(
            fn=_on_submit,
            inputs=[audio_in, text_in, tts_toggle, voice_picker, nbest_toggle],
            outputs=[transcript_out, reply_out, audio_out, tool_call_out, tool_result_out, diag_out],
        )
        text_in.submit(
            fn=_on_submit,
            inputs=[audio_in, text_in, tts_toggle, voice_picker, nbest_toggle],
            outputs=[transcript_out, reply_out, audio_out, tool_call_out, tool_result_out, diag_out],
        )
        clear_btn.click(
            fn=_on_clear,
            inputs=None,
            outputs=[audio_in, text_in, transcript_out, reply_out, audio_out, tool_call_out, tool_result_out, diag_out],
        )

    return demo


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch Marwari Farmer Voice Agent Gradio UI.")
    p.add_argument("--mock", action="store_true", help="Run instant offline CPU preview with mock ASR/SLM.")
    p.add_argument("--whisper-model", type=str, default=DEFAULT_WHISPER_MODEL_ID)
    p.add_argument("--base-model", type=str, default=DEFAULT_SLM_BASE_ID)
    p.add_argument(
        "--adapter",
        type=str,
        default=DEFAULT_SLM_ADAPTER_ID,
        help="HF adapter repo (pass '' for zero-shot Gemma-3-4B before Phase P3a completes).",
    )
    p.add_argument("--allow-external-tts", action="store_true", help="Allow opt-in Microsoft edge-tts in UI.")
    p.add_argument("--tts-voice", type=str, default=DEFAULT_TTS_VOICE)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load Gemma-3-4B in 4-bit NF4 (bitsandbytes, ~3 GB VRAM) for 15 GB GPUs such as Google Colab T4.",
    )
    p.add_argument(
        "--share",
        action="store_true",
        help="Opt-in temporary public gradio.live link (OFF by default; Colab inline iframe works without share).",
    )
    p.add_argument(
        "--log-jsonl",
        type=str,
        default=None,
        help="Optional local JSONL path (e.g., outputs/demo_traces.jsonl) to record completed text traces (no audio saved; OFF by default).",
    )
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    agent = build_agent(
        mock=args.mock,
        whisper_model=args.whisper_model,
        base_model=args.base_model,
        adapter_id=args.adapter or None,
        tts_voice=args.tts_voice,
        enable_tts=bool(args.allow_external_tts),
        device=args.device,
        dtype=args.dtype,
        load_in_4bit=bool(args.load_in_4bit),
    )
    quant_tag = " [4-bit NF4]" if args.load_in_4bit else ""
    mode_label = (
        "Mock Offline CPU Preview | Simulated agricultural data"
        if args.mock
        else f"Live models (Whisper={args.whisper_model}, SLM={args.adapter or args.base_model}{quant_tag}) | Simulated agricultural data"
    )
    demo = build_demo(
        agent,
        mode_label=mode_label,
        default_tts_voice=args.tts_voice,
        trace_log_path=args.log_jsonl,
    )
    demo.launch(server_name=args.host, server_port=args.port, share=bool(args.share))


if __name__ == "__main__":
    main()
