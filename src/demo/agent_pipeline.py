"""
End-to-End Marwari Farmer Voice Agent Runtime Pipeline (Zero Black Boxes).

Chains all locked project stages cleanly under a single runtime contract:
  16 kHz Marwari Audio (0.1s..30.0s, finite non-silent mono float32)
    -> ASRBackend (`Ved-iitm/whisper-v3-turbo-marwari-vaani`, forced `<|hi|>`, no torchcodec)
    -> Noisy Devanagari Transcript (control-tag sanitized)
    -> SLMBackend Turn 1 (`google/gemma-3-4b-it` + optional Phase P3a/P3b LoRA adapter)
    -> Strict `<tool_call>{flat JSON}</tool_call>` (unique tag, no duplicate keys, 6-intent schema)
    -> Deterministic Simulated Agri Tools (`src/evals/tools_mock.py`, snapshot dated)
    -> `<tool_result>{JSON}</tool_result>`
    -> SLMBackend Turn 2 -> `<reply>grounded spoken Marwari/Hindi (<40 words)</reply>`
    -> Enforced Grounding Gate (`verify_reply_grounded` withholds ungrounded replies before display/TTS)
    -> Strictly Opt-In External TTSBackend (`edge-tts`, per-call voice, async timeout, bounded temp files)

Important honest disclosures:
  - Agricultural quotes, weather, schemes, and advisories come from the static snapshot in
    `src/evals/tools_mock.py` (NOT live mandi or IMD APIs).
  - External `edge-tts` sends reply text to Microsoft's speech service and is therefore OFF by
    default (`--tts` opt-in in CLI, unchecked opt-in in Gradio UI).
  - Phase P3a adapters (`Ved-iitm/gemma-3-4b-marwari-noisy-sft`) are populated once Phase P3a
    finishes; pass `--adapter ''` to test zero-shot `google/gemma-3-4b-it` before then, and note
    CPU FP32 Gemma-3-4B requires ~17 GB RAM (GPU strongly recommended for live weights).
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import re
import tempfile
import threading
import time
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from src.asr.eval_asr import normalize_devanagari, script_fidelity_rate
from src.evals.tools_mock import (
    ACTION_INTENTS,
    CROP_ALIASES,
    MANDI_ALIASES,
    NON_ACTION_INTENTS,
    SCHEME_ALIASES,
    SNAPSHOT_DATE,
    execute_tool_call,
    format_tool_result,
    validate_tool_call_schema,
    verify_reply_grounded,
)
from src.slm.sft_gemma import (
    DEFAULT_MODEL_ID as DEFAULT_SLM_BASE_ID,
    TWO_STEP_SYSTEM_PROMPT,
    ChatTemplatePolicy,
    native_bf16_supported,
    render_chat,
    resolve_chat_template_policy,
)

DEFAULT_WHISPER_MODEL_ID = "Ved-iitm/whisper-v3-turbo-marwari-vaani"
DEFAULT_WHISPER_REVISION = "7ce3f5dfa47295de1229d1fceef397a63d374a82"
DEFAULT_SLM_ADAPTER_ID = "Ved-iitm/r2-gemma3-4b-v1-realistic-s43"
DEFAULT_TTS_VOICE = "hi-IN-MadhurNeural"
WHISPER_SAMPLE_RATE = 16_000
WHISPER_MAX_NEW_TOKENS = 224
SLM_TURN_MAX_NEW_TOKENS = 256
DEFAULT_ABSTENTION_THRESHOLD = 0.75
MIN_AUDIO_SEC = 0.1
MAX_AUDIO_SEC = 30.0
MIN_AUDIO_RMS = 1e-4
MAX_REPLY_WORDS = 39

# Verified final product presets (exact 40-char HF revisions from Round 1 + Round 2/2b/2c).
# Every 4B preset fits on a free Google Colab T4 (15.6 GB VRAM) in 4-bit NF4 (~5.6 to 6.4 GB total
# including Whisper-v3-turbo FP16), and automatically uses native BF16 on L4 / A100 / MI300X.
FINAL_PRODUCT_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemma_arm_d": {
        "label": "Best Overall — Gemma-3-4B Arm D (v1-realistic, s43)",
        "base_model": "google/gemma-3-4b-it",
        "base_revision": "093f9f388b31de276ce2de164bdc2081324b9767",
        "adapter_id": "Ved-iitm/r2-gemma3-4b-v1-realistic-s43",
        "adapter_revision": "9b72bde0d61dbb00e3b122c2cf05bad1cde49262",
        "gold100_p1_task": "53.0% (3-seed mean 51.3%, BF16)",
        "dev60_p1_task": "78.3% (3-seed mean 73.9%, BF16)",
        "notes": "Top overall accuracy (+25.7 pp vs Clean); with 5-best abstention (theta=0.75), 3-seed Arm D wrong actions drop -46.2% (19.7% -> 10.3%) at 75.0% Gold-100 coverage.",
    },
    "gemma_arm_f": {
        "label": "Best Entity / Colloquial — Gemma-3-4B Arm F (v2-realistic, s42)",
        "base_model": "google/gemma-3-4b-it",
        "base_revision": "093f9f388b31de276ce2de164bdc2081324b9767",
        "adapter_id": "Ved-iitm/r2-gemma3-4b-v2-realistic-s42",
        "adapter_revision": "405317ad6222ab33c5f19431555c61a8bca9028f",
        "gold100_p1_task": "49.0% (3-seed mean 44.7%)",
        "dev60_p1_task": "63.3% (3-seed mean 61.7%)",
        "notes": "Highest 4B Key-Entity accuracy (66.0%) and Slot F1 (66.4%); trained on broader colloquial P2-v2 phrasing.",
    },
    "qwen3_arm_d": {
        "label": "Best Cross-Family — Qwen3-4B Arm D (v1-realistic, s44)",
        "base_model": "Qwen/Qwen3-4B",
        "base_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "adapter_id": "Ved-iitm/r2-qwen3-4b-v1-realistic-s44",
        "adapter_revision": "c342396f63ed98bcaad3c4a1005ac10b5e544bfc",
        "gold100_p1_task": "47.0% (3-seed mean 45.7%)",
        "dev60_p1_task": "73.3% (3-seed mean 72.8%)",
        "notes": "Independent non-Gemma architecture (+20.0 pp vs Qwen3 Clean; non-gated base model).",
    },
    "gemma_dpo": {
        "label": "Best Casual Greetings — Gemma-3-4B Round-1 Noisy-SFT + Verifier-DPO",
        "base_model": "google/gemma-3-4b-it",
        "base_revision": "093f9f388b31de276ce2de164bdc2081324b9767",
        "adapter_id": "Ved-iitm/gemma-3-4b-marwari-noisy-grpo",
        "adapter_revision": "be5fdd7b987770b6215d181e2d5435cbae4bd2d7",
        "gold100_p1_task": "42.0% (blinded 72B Judge 44.0%, BF16)",
        "dev60_p1_task": "N/A (Round-1 checkpoint)",
        "notes": "80.0% (8/10) on unseen casual Marwari greetings (2 flips on greeting probe; 0 OOS->clarify flips on Gold-100 72B Judge).",
    },
    "gemma_arm_d_norelabel": {
        "label": "Mechanism Ablation — Gemma-3-4B Arm D-no-relabel (0 relabels, s42)",
        "base_model": "google/gemma-3-4b-it",
        "base_revision": "093f9f388b31de276ce2de164bdc2081324b9767",
        "adapter_id": "Ved-iitm/r2-gemma3-4b-v1-realistic-norelabel-s42",
        "adapter_revision": "1749e7847125efc28ea3805b66dd0e341b79351f",
        "gold100_p1_task": "47.0% (3-seed mean 46.3%)",
        "dev60_p1_task": "76.7% (3-seed mean 73.9%)",
        "notes": "Realistic ~17.5% CER without clarify relabeling (highest entity/F1 among v1 arms: 64.0% / 65.1%).",
    },
    "gemma_mild_noisy": {
        "label": "Baseline — Gemma-3-4B Mild Noisy-SFT (Arm B, s42)",
        "base_model": "google/gemma-3-4b-it",
        "base_revision": "093f9f388b31de276ce2de164bdc2081324b9767",
        "adapter_id": "Ved-iitm/gemma-3-4b-marwari-noisy-sft",
        "adapter_revision": "f7b1db7a4db31cbfcd131b184f2e3bec3eb8b4b8",
        "gold100_p1_task": "40.0% (3-seed mean 40.3%)",
        "dev60_p1_task": "73.3% (3-seed mean 67.2%)",
        "notes": "Trained on mild ~6.4% synthetic CER (Round-1 baseline).",
    },
    "gemma_clean": {
        "label": "Baseline — Gemma-3-4B Clean-Only SFT (Arm A, s42)",
        "base_model": "google/gemma-3-4b-it",
        "base_revision": "093f9f388b31de276ce2de164bdc2081324b9767",
        "adapter_id": "Ved-iitm/gemma-3-4b-marwari-clean-sft",
        "adapter_revision": "b56d673925b9a40eb949ba2271caf2be5a9c7fd9",
        "gold100_p1_task": "28.0% (3-seed mean 25.7%)",
        "dev60_p1_task": "31.7% (3-seed mean 32.8%)",
        "notes": "Trained on clean Devanagari only; shows severe drop under real Marwari ASR noise.",
    },
    "gemma_zeroshot": {
        "label": "Baseline — Zero-Shot Gemma-3-4B-IT (No Adapter)",
        "base_model": "google/gemma-3-4b-it",
        "base_revision": "093f9f388b31de276ce2de164bdc2081324b9767",
        "adapter_id": None,
        "adapter_revision": None,
        "gold100_p1_task": "0.0%",
        "dev60_p1_task": "N/A (not run on Dev-60)",
        "notes": "Base instruction-tuned model without Marwari tool-calling adaptation.",
    },
}

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_REPLY_RE = re.compile(r"<reply>\s*(.*?)\s*</reply>", re.DOTALL)
_CONTROL_TAG_RE = re.compile(
    r"(?:</?(?:tool_call|tool_result|reply|start_of_turn|end_of_turn|bos|eos|think)>|<\|(?:im_start|im_end|endoftext)\|>)",
    flags=re.IGNORECASE,
)

FALLBACK_PARSE_REPLY = (
    "माफ करजो सा, म्हैं आपरो सवाल ठीक सूं समझ कोनी पायो। "
    "कृपया दोबारा साफ बोलो या लिखो सा।"
)
FALLBACK_UNGROUNDED_REPLY = (
    "माफ करजो सा, सही आंकड़ा री पुष्टि कोनी हो पाई। "
    "कृपया थोड़ी देर बाद दोबारा पूछो या नजदीकी कृषि केंद्र सूं जानकारी लो सा।"
)
FALLBACK_MISSING_SLOT_MAP = {
    "crop": "भाव बतावण खातिर कृपया फसल रो नाम बताओ सा।",
    "mandi": "सही मंडी भाव खातिर कृपया अपनी मंडी रो नाम बताओ सा।",
    "district": "मौसम बतावण खातिर कृपया अपने जिला रो नाम बताओ सा।",
    "scheme": "कृपया बताओ सा कि आप किस सरकारी योजना के बारे में पूछ रह्या हो?",
    "issue": "सही सलाह खातिर कृपया फसल अर रोग या समस्या रो नाम बताओ सा।",
}


# ---- Audio Normalization (No torchcodec Dependency) ----


def load_audio_16k_mono(
    audio_input: Union[str, Path, Tuple[int, np.ndarray]],
    target_sr: int = WHISPER_SAMPLE_RATE,
    min_duration_sec: float = MIN_AUDIO_SEC,
    max_duration_sec: float = MAX_AUDIO_SEC,
    min_rms: float = MIN_AUDIO_RMS,
) -> Tuple[np.ndarray, int]:
    """
    Convert a filepath or `(sample_rate, ndarray)` tuple into validated 1D float32 mono audio at `target_sr`.
    Enforces finite samples, duration bounds (`0.1s..30.0s`), and non-silent RMS.
    """
    if isinstance(audio_input, (str, Path)):
        path = Path(audio_input)
        if not path.exists() or path.stat().st_size == 0:
            raise ValueError(f"Audio file is missing or empty: {path}")
        arr = None
        sr = 0
        try:
            import soundfile as sf

            data, sr = sf.read(str(path), always_2d=False)
            arr = np.asarray(data)
        except Exception as sf_exc:
            try:
                import librosa

                arr, sr = librosa.load(str(path), sr=None, mono=False)
                arr = np.asarray(arr)
            except Exception as lr_exc:
                raise ValueError(
                    f"Unsupported or corrupt audio file ({path.name}): {sf_exc}; fallback failed: {lr_exc}"
                ) from lr_exc
    elif isinstance(audio_input, tuple) and len(audio_input) == 2:
        sr, raw = audio_input
        sr = int(sr)
        arr = np.asarray(raw)
    else:
        raise TypeError(
            f"Expected audio filepath or (sample_rate, ndarray) tuple, got {type(audio_input).__name__}"
        )

    if arr.size == 0:
        raise ValueError("Input audio is empty.")
    if sr <= 0:
        raise ValueError(f"Invalid sample rate: {sr}")

    # Convert integer PCM cleanly (properly centering unsigned PCM like uint8!)
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        info = np.iinfo(arr.dtype)
        mid = (info.max + 1) / 2.0
        arr = (arr.astype(np.float32) - mid) / mid
    elif np.issubdtype(arr.dtype, np.signedinteger):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32, copy=False)

    if not np.isfinite(arr).all():
        raise ValueError("Input audio contains NaN or infinite samples.")

    if arr.ndim == 2:
        # Standard soundfile/Gradio arrays are (samples, channels); librosa mono=False is (channels, samples)
        if arr.shape[0] <= 2 and arr.shape[1] >= 16:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"Unsupported audio array shape: {arr.shape}")

    arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)

    duration_sec = len(arr) / float(sr)
    if duration_sec < min_duration_sec:
        raise ValueError(
            f"Audio is too short ({duration_sec:.2f}s < {min_duration_sec:.1f}s minimum)."
        )
    if duration_sec > max_duration_sec:
        raise ValueError(
            f"Audio exceeds {max_duration_sec:.0f}s Whisper single-window limit ({duration_sec:.1f}s); "
            "please record a shorter question."
        )

    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms < min_rms:
        raise ValueError("Audio appears silent (near-zero signal energy); please speak closer to the mic.")

    if sr != target_sr:
        import librosa

        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr).astype(np.float32, copy=False)
        sr = target_sr

    if not np.isfinite(arr).all():
        raise ValueError("Resampled audio contains non-finite values.")

    return arr, sr


# ---- Strict Structured Output Parsing & Sanitization ----


def sanitize_user_text(raw_text: str) -> str:
    """Strip internal XML/chat control tags from untrusted user text to prevent tag injection."""
    cleaned = _CONTROL_TAG_RE.sub(" ", str(raw_text or ""))
    return re.sub(r"\s+", " ", cleaned).strip()


def _load_json_reject_duplicates(raw_json: str) -> Any:
    def _pairs_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_json_key:{k}")
            out[k] = v
        return out

    return json.loads(raw_json, object_pairs_hook=_pairs_hook)


def parse_tool_call_tag(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Strictly extract a SINGLE `<tool_call>{JSON}</tool_call>` with no duplicate JSON keys,
    no conflicting second tool call, no injected `<tool_result>`, and valid 6-intent schema.
    """
    if not raw_text or not isinstance(raw_text, str):
        return None, "empty_turn1_output"
    if "<tool_result>" in raw_text or "</tool_result>" in raw_text:
        return None, "unexpected_tool_result_tag"

    matches = list(_TOOL_CALL_RE.finditer(raw_text))
    if not matches:
        return None, "missing_tool_call_tag"
    if len(matches) > 1:
        return None, "multiple_tool_call_tags"

    try:
        obj = _load_json_reject_duplicates(matches[0].group(1))
    except ValueError as exc:
        return None, f"invalid_tool_call_json:{exc}"
    except json.JSONDecodeError as exc:
        return None, f"invalid_tool_call_json:{exc.msg}"

    if not isinstance(obj, dict):
        return None, "schema_error:tool_call_must_be_object"
    if isinstance(obj.get("intent"), str):
        obj["intent"] = obj["intent"].strip()

    ok, err = validate_tool_call_schema(obj)
    if not ok:
        return obj, f"schema_error:{err}"

    # Verify structural cleanliness outside the tag:
    # Action intents should not carry spurious <reply> in Turn 1; non-action intents may carry <reply>.
    intent = str(obj["intent"])
    outside = (raw_text[: matches[0].start()] + " " + raw_text[matches[0].end() :]).strip()
    if intent in ACTION_INTENTS:
        if outside:
            return obj, "unexpected_trailing_text_in_action_turn1"
    else:
        reply_matches = list(_REPLY_RE.finditer(outside))
        if len(reply_matches) > 1:
            return obj, "multiple_reply_tags"
        if reply_matches:
            rem = (outside[: reply_matches[0].start()] + " " + outside[reply_matches[0].end() :]).strip()
            if rem:
                return obj, "unexpected_text_outside_tags"
        elif outside:
            return obj, "unexpected_text_outside_tags"

    return obj, None


def extract_reply_tag(
    raw_text: str,
    require_only_reply: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract a SINGLE `<reply>...</reply>` cleanly (rejects duplicate tags or `<tool_result>`).
    When `require_only_reply=True` (Turn 2 of action intents), also rejects ANY extraneous text
    or `<tool_call>` tags outside the single `<reply>...</reply>` span (Codex M7).
    """
    if not raw_text or not isinstance(raw_text, str):
        return None, "empty_reply_output"
    if "<tool_result>" in raw_text or "</tool_result>" in raw_text:
        return None, "unexpected_tool_result_in_reply"
    matches = list(_REPLY_RE.finditer(raw_text))
    if not matches:
        return None, "missing_reply_tag"
    if len(matches) > 1:
        return None, "multiple_reply_tags"
    if require_only_reply:
        outside = (raw_text[: matches[0].start()] + " " + raw_text[matches[0].end() :]).strip()
        if outside:
            return None, "unexpected_text_outside_reply_tag"
    cleaned = re.sub(r"\s+", " ", matches[0].group(1)).strip()
    if not cleaned:
        return None, "empty_reply_content"
    return cleaned, None


def format_tool_call_tag(tool_call: Dict[str, Any]) -> str:
    return f"<tool_call>{json.dumps(tool_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>"


def _deterministic_missing_slot_reply(tool_result: Dict[str, Any]) -> str:
    missing = tool_result.get("missing")
    if isinstance(missing, list) and missing:
        key = str(missing[0]).strip().lower()
        if key in FALLBACK_MISSING_SLOT_MAP:
            return FALLBACK_MISSING_SLOT_MAP[key]
    return FALLBACK_PARSE_REPLY


# ---- Backend Protocols ----


class ASRBackend(Protocol):
    def transcribe(self, audio_16k: np.ndarray, sample_rate: int = WHISPER_SAMPLE_RATE) -> str: ...


class SLMBackend(Protocol):
    def generate_turn(self, messages: Sequence[Dict[str, str]], max_new_tokens: int = 192) -> str: ...


class TTSBackend(Protocol):
    def synthesize(
        self,
        text: str,
        out_dir: Optional[Path] = None,
        voice: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]: ...


# ---- Live HF / Edge-TTS Backends ----


def _resolve_device_and_dtype(
    device: str = "auto",
    dtype: str = "auto",
    allow_fp16_auto: bool = True,
) -> Tuple[str, Any]:
    import torch

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    if dtype == "auto":
        if resolved_device.startswith("cuda"):
            if native_bf16_supported():
                resolved_dtype = torch.bfloat16
            elif allow_fp16_auto:
                resolved_dtype = torch.float16
            else:
                warnings.warn(
                    "GPU lacks native BF16 and Gemma-3 can overflow in FP16; defaulting to float32 "
                    "(pass --dtype float16 explicitly only after verifying finite logits).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                resolved_dtype = torch.float32
        else:
            resolved_dtype = torch.float32
    elif dtype == "bfloat16":
        resolved_dtype = torch.bfloat16
    elif dtype == "float16":
        resolved_dtype = torch.float16
    elif dtype == "float32":
        resolved_dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype={dtype!r}")

    return resolved_device, resolved_dtype


def _load_pretrained_compat(model_cls: Any, model_id: str, dtype: Any, **extra: Any) -> Any:
    try:
        return model_cls.from_pretrained(model_id, dtype=dtype, **extra)
    except TypeError as exc:
        if "dtype" in str(exc):
            return model_cls.from_pretrained(model_id, torch_dtype=dtype, **extra)
        raise


class WhisperASRBackend:
    """Fine-tuned Whisper-v3-turbo inference matching Phase P1 forced `<|hi|>` decoding."""

    def __init__(
        self,
        model_id: str = DEFAULT_WHISPER_MODEL_ID,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = WHISPER_MAX_NEW_TOKENS,
        revision: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.model_id = model_id
        self.revision = revision
        self.device, self.dtype = _resolve_device_and_dtype(device, dtype, allow_fp16_auto=True)
        self.max_new_tokens = int(max_new_tokens)

        rev_kw: Dict[str, Any] = {}
        if revision and not Path(model_id).exists():
            rev_kw["revision"] = str(revision)

        self.processor = AutoProcessor.from_pretrained(model_id, **rev_kw)
        self.model = _load_pretrained_compat(
            WhisperForConditionalGeneration, model_id, self.dtype, **rev_kw
        ).to(self.device)
        self._clear_legacy_forced_ids(self.model)
        self.model.eval()
        self._torch = torch

    @staticmethod
    def _clear_legacy_forced_ids(model: Any) -> None:
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "forced_decoder_ids", None) is not None:
            gen_cfg.forced_decoder_ids = None
        cfg = getattr(model, "config", None)
        if cfg is not None and getattr(cfg, "forced_decoder_ids", None) is not None:
            cfg.forced_decoder_ids = None

    def transcribe(self, audio_16k: np.ndarray, sample_rate: int = WHISPER_SAMPLE_RATE) -> str:
        inputs = self.processor.feature_extractor(
            audio_16k,
            sampling_rate=sample_rate,
            return_tensors="pt",
        )
        feats = inputs.input_features.to(device=self.device, dtype=self.dtype)
        with self._torch.no_grad():
            pred_ids = self.model.generate(
                feats,
                language="hi",
                task="transcribe",
                max_new_tokens=self.max_new_tokens,
            )
        text = self.processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)[0]
        return re.sub(r"\s+", " ", text).strip()

    def transcribe_nbest(
        self,
        audio_16k: np.ndarray,
        sample_rate: int = WHISPER_SAMPLE_RATE,
        num_beams: int = 5,
    ) -> List[str]:
        """
        Return K Whisper beam hypotheses using `GenerationMixin.generate` with explicit Hindi
        `decoder_input_ids` (bypassing the `transformers 5.27.1` duplicate-beam bug).
        """
        if num_beams <= 1:
            return [self.transcribe(audio_16k, sample_rate=sample_rate)]
        from transformers import GenerationMixin
        from src.evals.nbest_abstention import _resolve_whisper_decoder_init_ids

        init_ids = _resolve_whisper_decoder_init_ids(self.processor, self.model)
        decoder_input_ids = self._torch.tensor([init_ids], dtype=self._torch.long, device=self.device)
        inputs = self.processor.feature_extractor(
            audio_16k,
            sampling_rate=sample_rate,
            return_tensors="pt",
        )
        feats = inputs.input_features.to(device=self.device, dtype=self.dtype)
        with self._torch.no_grad():
            gen_out = GenerationMixin.generate(
                self.model,
                inputs=feats,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=int(num_beams),
                num_return_sequences=int(num_beams),
                return_dict_in_generate=True,
                output_scores=False,
            )
        texts = self.processor.tokenizer.batch_decode(
            gen_out.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if len(texts) != int(num_beams):
            raise RuntimeError(
                f"Whisper N-best cardinality mismatch: expected {int(num_beams)}, got {len(texts)}"
            )
        return [re.sub(r"\s+", " ", t).strip() for t in texts]


class GemmaSLMBackend:
    """
    Gemma-3-4B-IT or Qwen3-4B (+ optional LoRA adapter) using exact `sft_gemma.py`
    chat template policy (auto `enable_thinking=False` on Qwen3, `fold_system_into_user`
    on Gemma-3), `add_special_tokens=False` tokenization, and explicit
    `[eos_token_id, <end_of_turn>, <|im_end|>]` stopping.

    Supports `load_in_4bit=True` (NF4 via bitsandbytes, ~4 to 5 GB VRAM) for 15 GB GPUs such as
    Google Colab T4, using native BF16 compute when supported and FP32 compute on non-BF16 GPUs
    to avoid Gemma-3 FP16 activation overflow.
    """

    def __init__(
        self,
        base_model_id: str = DEFAULT_SLM_BASE_ID,
        adapter_id: Optional[str] = DEFAULT_SLM_ADAPTER_ID,
        device: str = "auto",
        dtype: str = "auto",
        load_in_4bit: bool = False,
        base_revision: Optional[str] = None,
        adapter_revision: Optional[str] = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.base_model_id = base_model_id
        self.adapter_id = adapter_id
        self.base_revision = base_revision
        self.adapter_revision = adapter_revision
        self.load_in_4bit = bool(load_in_4bit)
        # Refuse silent FP16 fallback for Gemma-3 (can overflow on non-BF16 GPUs);
        # when load_in_4bit=True on non-BF16 GPUs (e.g. T4), intentionally keep FP32 non-quantized dtype.
        with warnings.catch_warnings():
            if self.load_in_4bit:
                warnings.simplefilter("ignore", RuntimeWarning)
            self.device, self.dtype = _resolve_device_and_dtype(device, dtype, allow_fp16_auto=False)
        if self.load_in_4bit and not self.device.startswith("cuda"):
            raise ValueError("load_in_4bit=True requires a CUDA/ROCm GPU (not supported on CPU).")

        base_rev_kw: Dict[str, Any] = {}
        if base_revision and not Path(base_model_id).exists():
            base_rev_kw["revision"] = str(base_revision)
        adapter_rev_kw: Dict[str, Any] = {}
        if adapter_id and adapter_revision and not Path(adapter_id).exists():
            adapter_rev_kw["revision"] = str(adapter_revision)

        if adapter_id:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(adapter_id, **adapter_rev_kw)
            except (OSError, FileNotFoundError):
                self.tokenizer = AutoTokenizer.from_pretrained(base_model_id, **base_rev_kw)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(base_model_id, **base_rev_kw)
        self.policy: ChatTemplatePolicy = resolve_chat_template_policy(self.tokenizer)

        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            compute_dtype = torch.bfloat16 if native_bf16_supported() else torch.float32
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            # Pass self.dtype explicitly so embeddings, norms, and lm_head stay FP32 on T4 (never FP16 overflow),
            # and do NOT call `.to(device)` on 4-bit bitsandbytes models.
            base_model = _load_pretrained_compat(
                AutoModelForCausalLM,
                base_model_id,
                self.dtype,
                quantization_config=bnb_cfg,
                device_map={"": self.device},
                **base_rev_kw,
            )
            if adapter_id:
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(base_model, adapter_id, **adapter_rev_kw)
            else:
                self.model = base_model
        else:
            base_model = _load_pretrained_compat(
                AutoModelForCausalLM, base_model_id, self.dtype, **base_rev_kw
            ).to(self.device)
            if adapter_id:
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(base_model, adapter_id, **adapter_rev_kw).to(self.device)
            else:
                self.model = base_model
        self.model.eval()
        self._torch = torch

    def build_prompt_ids(self, messages: Sequence[Dict[str, str]]) -> List[int]:
        prompt_str = render_chat(
            self.tokenizer,
            messages,
            add_generation_prompt=True,
            policy=self.policy,
        )
        return self.tokenizer.encode(prompt_str, add_special_tokens=False)

    def resolve_stop_token_ids(self) -> Optional[List[int]]:
        """Include model EOS plus `<end_of_turn>` (Gemma-3) and `<|im_end|>` (Qwen3)."""
        stop_ids: List[int] = []
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos_id, int):
            stop_ids.append(eos_id)
        elif isinstance(eos_id, (list, tuple)):
            stop_ids.extend(int(x) for x in eos_id if isinstance(x, int))

        conv = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if callable(conv):
            for tok in ("<end_of_turn>", "<|im_end|>"):
                tid = conv(tok)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in stop_ids:
                    stop_ids.append(tid)
        return stop_ids or None

    def generate_turn(self, messages: Sequence[Dict[str, str]], max_new_tokens: int = SLM_TURN_MAX_NEW_TOKENS) -> str:
        prompt_ids = self.build_prompt_ids(messages)
        input_ids = self._torch.tensor([prompt_ids], dtype=self._torch.long, device=self.device)
        attention_mask = self._torch.ones_like(input_ids)

        pad_id = (
            self.tokenizer.pad_token_id
            if getattr(self.tokenizer, "pad_token_id", None) is not None
            else getattr(self.tokenizer, "eos_token_id", None)
        )
        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
        }
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id
        stop_ids = self.resolve_stop_token_ids()
        if stop_ids is not None:
            gen_kwargs["eos_token_id"] = stop_ids if len(stop_ids) > 1 else stop_ids[0]

        with self._torch.no_grad():
            output_ids = self.model.generate(**gen_kwargs)

        gen_ids = output_ids[0, len(prompt_ids) :].tolist()
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


class EdgeTTSBackend:
    """
    Strictly opt-in external TTS via Microsoft `edge-tts`.
    Request-local voice selection, UUID filenames, bounded temp retention, and real async timeout.
    """

    def __init__(
        self,
        voice: str = DEFAULT_TTS_VOICE,
        timeout_sec: float = 15.0,
        max_retained_files: int = 20,
    ) -> None:
        self.voice = voice
        self.timeout_sec = float(timeout_sec)
        self.max_retained_files = int(max_retained_files)

    async def _save_async(self, text: str, path: str, voice: str) -> None:
        import edge_tts

        comm = edge_tts.Communicate(text=text, voice=voice)
        await asyncio.wait_for(comm.save(path), timeout=self.timeout_sec)

    def _prune_old_files(self, target_dir: Path) -> None:
        try:
            mp3s = sorted(
                target_dir.glob("reply_*.mp3"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for stale in mp3s[self.max_retained_files :]:
                stale.unlink(missing_ok=True)
        except OSError:
            pass

    def synthesize(
        self,
        text: str,
        out_dir: Optional[Path] = None,
        voice: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        if not text or not text.strip():
            return None, "empty_tts_text"
        chosen_voice = (voice or self.voice).strip() or DEFAULT_TTS_VOICE
        out_path: Optional[Path] = None
        try:
            target_dir = Path(out_dir) if out_dir else Path(tempfile.gettempdir()) / "marwari_voice_tts"
            target_dir.mkdir(parents=True, exist_ok=True)
            out_path = target_dir / f"reply_{uuid.uuid4().hex}.mp3"

            try:
                asyncio.get_running_loop()
                has_loop = True
            except RuntimeError:
                has_loop = False

            if has_loop:
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                fut = pool.submit(asyncio.run, self._save_async(text, str(out_path), chosen_voice))
                try:
                    fut.result(timeout=self.timeout_sec + 2.0)
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
            else:
                asyncio.run(self._save_async(text, str(out_path), chosen_voice))

            if out_path.exists() and out_path.stat().st_size > 0:
                self._prune_old_files(target_dir)
                return str(out_path), None
            out_path.unlink(missing_ok=True)
            return None, "tts_produced_empty_file"
        except Exception as exc:
            if out_path is not None:
                out_path.unlink(missing_ok=True)
            return None, f"tts_unavailable:{type(exc).__name__}:{exc}"


class NullTTSBackend:
    """Local no-op TTS backend (default privacy-preserving backend when external TTS is off)."""

    def synthesize(
        self,
        text: str,
        out_dir: Optional[Path] = None,
        voice: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        return None, None


# ---- Offline Deterministic Mock Backends (CPU Verification & Demo Preview) ----


class MockASRBackend:
    """Deterministic offline ASR stub for CPU tests and UI preview without model downloads."""

    def __init__(
        self,
        default_transcript: str = "आज ना गोर मंडी में जी रा रो भाओ कतरो है सा",
        default_nbest: Optional[Sequence[str]] = None,
    ) -> None:
        self.default_transcript = default_transcript
        self.default_nbest = list(default_nbest) if default_nbest else None

    def transcribe(self, audio_16k: np.ndarray, sample_rate: int = WHISPER_SAMPLE_RATE) -> str:
        if audio_16k.size == 0 or sample_rate != WHISPER_SAMPLE_RATE:
            raise ValueError("MockASRBackend expects non-empty 16 kHz mono float32 audio.")
        return self.default_transcript

    def transcribe_nbest(
        self,
        audio_16k: np.ndarray,
        sample_rate: int = WHISPER_SAMPLE_RATE,
        num_beams: int = 5,
    ) -> List[str]:
        if audio_16k.size == 0 or sample_rate != WHISPER_SAMPLE_RATE:
            raise ValueError("MockASRBackend expects non-empty 16 kHz mono float32 audio.")
        if self.default_nbest:
            return list(self.default_nbest[:num_beams])
        return [self.default_transcript] * max(1, int(num_beams))


class MockSLMBackend:
    """
    Deterministic two-step mock SLM exercising all 6 locked intents + `tools_mock.py` grounding.
    Uses whole-token matching to avoid substring collisions (`सबसे`/`बस`, `मेहंदी`/`मेह`, `मूंगफली`/`मूंग`).
    """

    _OOS_WORDS = frozenset({"क्रिकेट", "मैच", "फिल्म", "सिनेमा", "ट्रेन", "रेल", "बस", "किराया", "ओटीपी", "otp"})
    _WEATHER_WORDS = frozenset({"मौसम", "मोसम", "बारिश", "बारीस", "मेह", "पाळो", "पालो", "पाला", "लू", "ओळा", "ओला", "आंधी", "तापमान", "कोहरा"})
    _ADVISORY_WORDS = frozenset({"रोग", "कीड़ा", "चेपा", "चरमा", "दीमक", "खाद", "यूरिया", "डीएपी", "बुवाई", "बीज", "सिंचाई", "इलाज", "दवाई", "छिड़काव"})
    _PRICE_WORDS = frozenset({"भाव", "भाओ", "रेट", "rate", "मंडी", "एमएसपी", "msp", "क्विंटल"})

    _CROP_HI = {
        "jeera": "जीरा", "isabgol": "ईसबगोल", "bajra": "बाजरी", "guar": "ग्वार",
        "moth": "मोठ", "moong": "मूंग", "sarson": "सरसों", "wheat": "गेहूं",
        "chana": "चणा", "onion": "प्याज", "cotton": "कपास", "garlic": "लहसुन",
        "til": "तिल", "taramira": "तारामीरा", "mehndi": "मेहंदी", "groundnut": "मूंगफली",
    }
    _MANDI_HI = {
        "nagaur": "नागौर", "merta": "मेड़ता", "jodhpur": "जोधपुर", "bikaner": "बीकानेर",
        "nokha": "नोखा", "pali": "पाली", "barmer": "बाड़मेर", "sikar": "सीकर",
        "churu": "चूरू", "ajmer": "अजमेर", "kota": "कोटा", "jaipur": "जयपुर",
        "didwana": "डीडवाना", "alwar": "अलवर", "jalore": "जालोर",
    }

    @staticmethod
    def _find_aliases_whole_token(text_norm: str, alias_map: Dict[str, str]) -> List[str]:
        padded = f" {text_norm} "
        matches: List[Tuple[int, int, str]] = []
        for alias, canon in alias_map.items():
            needle = f" {alias} "
            start = 0
            while True:
                pos = padded.find(needle, start)
                if pos == -1:
                    break
                matches.append((pos, pos + len(alias), canon))
                start = pos + 1
        matches.sort(key=lambda m: (-(m[1] - m[0]), m[0]))
        accepted: List[Tuple[int, int, str]] = []
        found: List[str] = []
        for s, e, canon in matches:
            if any(as_ <= s and e <= ae and ac != canon for as_, ae, ac in accepted):
                continue
            accepted.append((s, e, canon))
            if canon not in found:
                found.append(canon)
        return found

    def _route_turn1(self, user_text: str) -> str:
        low = normalize_devanagari(user_text).lower()
        compact = low.replace("ना गोर", "नागौर").replace("जी रा", "जीरा").replace("बाज री", "बाजरी")
        tokens = set(compact.split())

        if tokens & self._OOS_WORDS:
            tc = {"intent": "out_of_scope", "reason": "non_agri_query"}
            reply = "माफ करजो सा, म्हैं केवल खेती, मंडी भाव, मौसम अर सरकारी योजनाओं री जानकारी दे सकूं हूं।"
            return f"{format_tool_call_tag(tc)}\n<reply>{reply}</reply>"

        schemes = self._find_aliases_whole_token(compact, SCHEME_ALIASES)
        if schemes:
            query = "helpline" if "हेल्पलाइन" in tokens else ("subsidy" if (tokens & {"सब्सिडी", "अनुदान"}) else "status_check")
            tc = {"intent": "govt_scheme", "scheme": schemes[0], "query": query}
            return format_tool_call_tag(tc)

        crops = self._find_aliases_whole_token(compact, CROP_ALIASES)
        mandis = self._find_aliases_whole_token(compact, MANDI_ALIASES)

        if tokens & self._ADVISORY_WORDS:
            if not crops:
                tc = {"intent": "clarify", "missing": ["crop", "issue"]}
                return f"{format_tool_call_tag(tc)}\n<reply>सही सलाह खातिर कृपया फसल अर रोग रो नाम बताओ सा।</reply>"
            crop = crops[0]
            issue = "blight"
            if tokens & {"चेपा", "माहू", "aphid"}:
                issue = "aphids"
            elif tokens & {"खाद", "यूरिया", "डीएपी"}:
                issue = "fertilizer"
            elif tokens & {"सिंचाई", "पानी"}:
                issue = "first_irrigation" if crop == "wheat" else "drip_irrigation"
            elif tokens & {"बुवाई", "बीज"}:
                issue = "sowing_seed_rate"
            elif "दीमक" in tokens:
                issue = "termites"
            tc = {"intent": "crop_advisory", "crop": crop, "issue": issue}
            return format_tool_call_tag(tc)

        if tokens & self._WEATHER_WORDS:
            if not mandis:
                tc = {"intent": "clarify", "missing": ["district"]}
                return f"{format_tool_call_tag(tc)}\n<reply>मौसम बतावण खातिर कृपया अपने जिला रो नाम बताओ सा।</reply>"
            event = "rain"
            if tokens & {"पाळो", "पालो", "पाला"}:
                event = "frost"
            elif "लू" in tokens:
                event = "heatwave"
            elif tokens & {"ओळा", "ओला"}:
                event = "hail"
            day = "tomorrow" if (tokens & {"कल", "काले"}) else ("tonight" if "रात" in tokens else "today")
            tc = {"intent": "weather_forecast", "district": mandis[0], "day": day, "event": event}
            return format_tool_call_tag(tc)

        if (tokens & self._PRICE_WORDS) or crops or mandis:
            if crops and mandis:
                day = "yesterday" if "कल" in tokens else "today"
                tc = {"intent": "mandi_price", "crop": ",".join(crops[:2]), "mandi": ",".join(mandis[:2]), "day": day}
                return format_tool_call_tag(tc)
            if mandis and not crops:
                tc = {"intent": "clarify", "mandi": mandis[0], "missing": ["crop"]}
                m_hi = self._MANDI_HI.get(mandis[0], mandis[0])
                return f"{format_tool_call_tag(tc)}\n<reply>{m_hi} मंडी रो भाव बतावण खातिर कृपया फसल रो नाम बताओ सा।</reply>"
            if crops and not mandis:
                tc = {"intent": "clarify", "crop": crops[0], "missing": ["mandi"]}
                c_hi = self._CROP_HI.get(crops[0], crops[0])
                return f"{format_tool_call_tag(tc)}\n<reply>{c_hi} रो भाव बतावण खातिर कृपया अपनी मंडी रो नाम बताओ सा।</reply>"

        tc = {"intent": "clarify", "missing": ["crop", "mandi"]}
        return f"{format_tool_call_tag(tc)}\n<reply>कृपया फसल अर मंडी या अपने जिला रो नाम साफ बताओ सा।</reply>"

    def _reply_from_tool_result(self, tool_result: Dict[str, Any]) -> str:
        status = tool_result.get("status")
        intent = tool_result.get("intent")
        if status != "ok":
            return "<reply>माफ करजो सा, इण विषय री ताजा जानकारी अभी उपलब्ध नहीं है। कृपया नजदीकी कृषि केंद्र सूं पूछो सा।</reply>"

        if intent == "mandi_price":
            quotes = tool_result.get("quotes") or []
            if not quotes:
                return "<reply>माफ करजो सा, ताजा मंडी भाव अभी उपलब्ध नहीं है।</reply>"
            parts: List[str] = []
            for q in quotes[:2]:
                m_hi = self._MANDI_HI.get(q.get("mandi", ""), q.get("mandi", ""))
                c_hi = self._CROP_HI.get(q.get("crop", ""), q.get("crop", ""))
                if "modal_price" in q:
                    parts.append(
                        f"{m_hi} मंडी में {c_hi} रो भाव {q['min_price']} से {q['max_price']} अर औसत {q['modal_price']} रुपया प्रति क्विंटल है"
                    )
                elif "msp_inr_per_qtl" in q:
                    parts.append(f"{c_hi} रो सरकारी एमएसपी {q['msp_inr_per_qtl']} रुपया प्रति क्विंटल है")
            return f"<reply>{' । '.join(parts)}।</reply>"

        if intent == "weather_forecast":
            d_hi = self._MANDI_HI.get(tool_result.get("district", ""), tool_result.get("district", ""))
            return (
                f"<reply>{d_hi} में न्यूनतम तापमान {tool_result['min_temp_c']} डिग्री अर अधिकतम "
                f"{tool_result['max_temp_c']} डिग्री रहसी, बारिश री संभावना {tool_result['rain_prob_pct']}% है।</reply>"
            )

        if intent == "govt_scheme":
            name = tool_result.get("name", tool_result.get("scheme", "योजना"))
            if "installment_inr" in tool_result:
                return (
                    f"<reply>{name} में हर साल {tool_result['annual_benefit_inr']} रुपया अर हर किस्त में "
                    f"{tool_result['installment_inr']} रुपया मिलै है।</reply>"
                )
            if "claim_deadline_hours" in tool_result:
                return (
                    f"<reply>{name} में नुकसान री सूचना {tool_result['claim_deadline_hours']} घंटे में "
                    f"हेल्पलाइन {tool_result['helpline']} पे देवो।</reply>"
                )
            if "subsidy_pct" in tool_result:
                return f"<reply>{name} में सरकार {tool_result['subsidy_pct']}% सब्सिडी देवै है। आवेदन राज किसान साथी पोर्टल या ई-मित्र सूं करो।</reply>"
            return f"<reply>{name} री जानकारी खातिर नजदीकी ई-मित्र या कृषि विभाग सूं संपर्क करो सा।</reply>"

        if intent == "crop_advisory":
            advs = tool_result.get("advisories") or []
            if advs:
                adv = advs[0]
                c_hi = self._CROP_HI.get(adv.get("crop", ""), adv.get("crop", ""))
                if "urea_kg_per_ha" in adv and "dap_kg_per_ha" in adv:
                    return (
                        f"<reply>{c_hi} में प्रति हेक्टेयर {adv['urea_kg_per_ha']} किलो यूरिया अर "
                        f"{adv['dap_kg_per_ha']} किलो डीएपी डालो सा।</reply>"
                    )
                if "seed_rate_kg_per_ha" in adv:
                    return f"<reply>{c_hi} री बुवाई खातिर प्रति हेक्टेयर {adv['seed_rate_kg_per_ha']} किलो बीज दर ठीक रहसी।</reply>"
                if "days_after_sowing" in adv:
                    return f"<reply>{c_hi} में पहली सिंचाई बुवाई के {adv['days_after_sowing']} दिन बाद करो सा।</reply>"
                return f"<reply>{c_hi} री फसल सुरक्षा खातिर सिफारिश की गई दवाई रो शाम के समय छिड़काव करो सा।</reply>"

        return "<reply>माफ करजो सा, इण विषय री जानकारी अभी उपलब्ध नहीं है।</reply>"

    def generate_turn(self, messages: Sequence[Dict[str, str]], max_new_tokens: int = 192) -> str:
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = str(msg.get("content", ""))
                break

        tr_match = re.search(r"<tool_result>\s*(\{.*\})\s*</tool_result>", last_user, re.DOTALL)
        if tr_match:
            tool_result = json.loads(tr_match.group(1))
            return self._reply_from_tool_result(tool_result)
        return self._route_turn1(last_user)


# ---- End-to-End Orchestrator & Trace ----


@dataclass
class AgentTurnTrace:
    transcript: str
    transcript_sfr: float
    intent: Optional[str]
    tool_call: Optional[Dict[str, Any]]
    tool_result: Optional[Dict[str, Any]]
    reply_text: str
    reply_word_count: int
    reply_sfr: float
    schema_valid: bool
    schema_error: Optional[str]
    grounded: bool
    grounding_status: Literal["pass", "fail", "not_applicable"]
    grounding_errors: List[str] = field(default_factory=list)
    rejected_reply_text: Optional[str] = None
    fallback_used: bool = False
    word_limit_exceeded: bool = False
    data_source: str = f"simulated_agri_snapshot ({SNAPSHOT_DATE})"
    tts_audio_path: Optional[str] = None
    tts_warning: Optional[str] = None
    raw_turn1: str = ""
    raw_turn2: str = ""
    asr_ms: float = 0.0
    slm_turn1_ms: float = 0.0
    tool_ms: float = 0.0
    slm_turn2_ms: float = 0.0
    tts_ms: float = 0.0
    total_ms: float = 0.0
    nbest_hypotheses: List[str] = field(default_factory=list)
    nbest_agreement: Optional[float] = None
    nbest_abstained: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MarwariVoiceAgent:
    """Locked 6-intent two-step Marwari Voice Agent orchestrator with enforced grounding gate."""

    def __init__(
        self,
        asr_backend: ASRBackend,
        slm_backend: SLMBackend,
        tts_backend: Optional[TTSBackend] = None,
        system_prompt: str = TWO_STEP_SYSTEM_PROMPT,
    ) -> None:
        self.asr = asr_backend
        self.slm = slm_backend
        self.tts: TTSBackend = tts_backend or NullTTSBackend()
        self.system_prompt = system_prompt
        self._inference_lock = threading.Lock()

    def _finish_from_turn1(
        self,
        clean_transcript: str,
        raw_turn1: str,
        slm_turn1_ms: float,
        t_start: float,
        synthesize_audio: bool = False,
        tts_out_dir: Optional[Path] = None,
        tts_voice: Optional[str] = None,
        asr_ms: float = 0.0,
        nbest_hypotheses: Optional[List[str]] = None,
        nbest_agreement: Optional[float] = None,
        nbest_abstained: bool = False,
    ) -> AgentTurnTrace:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": clean_transcript},
        ]

        tool_call, schema_error = parse_tool_call_tag(raw_turn1)
        schema_valid = tool_call is not None and schema_error is None
        intent = str(tool_call["intent"]).strip() if schema_valid and tool_call else None

        tool_result: Optional[Dict[str, Any]] = None
        raw_turn2 = ""
        tool_ms = 0.0
        slm_turn2_ms = 0.0
        fallback_used = False
        reply_text: Optional[str] = None
        reply_parse_err: Optional[str] = None
        skip_grounding = False

        if schema_valid and intent in ACTION_INTENTS and tool_call is not None:
            t_tool = time.perf_counter()
            tool_result = execute_tool_call(tool_call)
            tool_ms = (time.perf_counter() - t_tool) * 1000.0

            # Never send untrained `missing_slot` or `invalid` tool results into unconstrained Turn 2
            if tool_result.get("status") in ("missing_slot", "invalid"):
                fallback_used = True
                reply_text = _deterministic_missing_slot_reply(tool_result)
                skip_grounding = True
            else:
                tool_result_text = format_tool_result(tool_result)
                turn2_messages = [
                    *messages,
                    {"role": "assistant", "content": format_tool_call_tag(tool_call)},
                    {"role": "user", "content": tool_result_text},
                ]
                t2 = time.perf_counter()
                with self._inference_lock:
                    raw_turn2 = self.slm.generate_turn(turn2_messages, max_new_tokens=SLM_TURN_MAX_NEW_TOKENS)
                slm_turn2_ms = (time.perf_counter() - t2) * 1000.0

                reply_text, reply_parse_err = extract_reply_tag(raw_turn2)
                if not reply_text:
                    fallback_used = True
                    reply_text = FALLBACK_PARSE_REPLY
                    skip_grounding = True
        elif schema_valid and intent in NON_ACTION_INTENTS:
            reply_text, reply_parse_err = extract_reply_tag(raw_turn1)
            if not reply_text:
                fallback_used = True
                reply_text = FALLBACK_PARSE_REPLY
                skip_grounding = True
        else:
            fallback_used = True
            reply_text = FALLBACK_PARSE_REPLY
            skip_grounding = True

        # Enforced grounding gate: NEVER deliver or speak a reply that fails grounding!
        rejected_reply_text: Optional[str] = None
        grounding_errors: List[str] = []
        grounding_status: Literal["pass", "fail", "not_applicable"]
        grounded = False

        if skip_grounding:
            grounding_status = "not_applicable"
            if reply_parse_err:
                grounding_errors = [reply_parse_err]
        else:
            ok_ground, g_errs = verify_reply_grounded(
                reply_text,
                tool_result,
                user_text=clean_transcript,
            )
            if ok_ground:
                grounded = True
                grounding_status = "pass"
            else:
                grounded = False
                grounding_status = "fail"
                grounding_errors = g_errs
                rejected_reply_text = reply_text
                reply_text = FALLBACK_UNGROUNDED_REPLY
                fallback_used = True

        reply_words = reply_text.split()
        word_limit_exceeded = len(reply_words) > MAX_REPLY_WORDS

        # Strictly opt-in TTS synthesis (always uses final safe `reply_text`, never `rejected_reply_text`)
        tts_audio_path: Optional[str] = None
        tts_warning: Optional[str] = None
        tts_ms = 0.0
        if synthesize_audio:
            t_tts = time.perf_counter()
            tts_audio_path, tts_warning = self.tts.synthesize(
                reply_text,
                out_dir=tts_out_dir,
                voice=tts_voice,
            )
            tts_ms = (time.perf_counter() - t_tts) * 1000.0

        total_ms = asr_ms + (time.perf_counter() - t_start) * 1000.0
        return AgentTurnTrace(
            transcript=clean_transcript,
            transcript_sfr=round(script_fidelity_rate(clean_transcript), 4),
            intent=intent,
            tool_call=tool_call,
            tool_result=tool_result,
            reply_text=reply_text,
            reply_word_count=len(reply_words),
            reply_sfr=round(script_fidelity_rate(reply_text), 4),
            schema_valid=schema_valid,
            schema_error=schema_error,
            grounded=grounded,
            grounding_status=grounding_status,
            grounding_errors=grounding_errors,
            rejected_reply_text=rejected_reply_text,
            fallback_used=fallback_used,
            word_limit_exceeded=word_limit_exceeded,
            tts_audio_path=tts_audio_path,
            tts_warning=tts_warning,
            raw_turn1=raw_turn1,
            raw_turn2=raw_turn2,
            asr_ms=round(asr_ms, 2),
            slm_turn1_ms=round(slm_turn1_ms, 2),
            tool_ms=round(tool_ms, 2),
            slm_turn2_ms=round(slm_turn2_ms, 2),
            tts_ms=round(tts_ms, 2),
            total_ms=round(total_ms, 2),
            nbest_hypotheses=list(nbest_hypotheses or []),
            nbest_agreement=nbest_agreement,
            nbest_abstained=bool(nbest_abstained),
        )

    def run_text(
        self,
        transcript: str,
        synthesize_audio: bool = False,
        tts_out_dir: Optional[Path] = None,
        tts_voice: Optional[str] = None,
        asr_ms: float = 0.0,
    ) -> AgentTurnTrace:
        t_start = time.perf_counter()
        clean_transcript = sanitize_user_text(transcript)
        if not clean_transcript:
            raise ValueError("Transcript is empty after sanitization.")

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": clean_transcript},
        ]

        # Turn 1: Emit `<tool_call>` (plus `<reply>` for clarify / out_of_scope)
        t1 = time.perf_counter()
        with self._inference_lock:
            raw_turn1 = self.slm.generate_turn(messages, max_new_tokens=SLM_TURN_MAX_NEW_TOKENS)
        slm_turn1_ms = (time.perf_counter() - t1) * 1000.0
        return self._finish_from_turn1(
            clean_transcript=clean_transcript,
            raw_turn1=raw_turn1,
            slm_turn1_ms=slm_turn1_ms,
            t_start=t_start,
            synthesize_audio=synthesize_audio,
            tts_out_dir=tts_out_dir,
            tts_voice=tts_voice,
            asr_ms=asr_ms,
        )

    def run_audio(
        self,
        audio_input: Union[str, Path, Tuple[int, np.ndarray]],
        synthesize_audio: bool = False,
        tts_out_dir: Optional[Path] = None,
        tts_voice: Optional[str] = None,
        enable_nbest_abstention: bool = False,
        abstention_threshold: float = DEFAULT_ABSTENTION_THRESHOLD,
        num_beams: int = 5,
    ) -> AgentTurnTrace:
        t0 = time.perf_counter()
        audio_16k, sr = load_audio_16k_mono(audio_input, target_sr=WHISPER_SAMPLE_RATE)
        if not enable_nbest_abstention:
            with self._inference_lock:
                transcript = self.asr.transcribe(audio_16k, sample_rate=sr)
            asr_ms = (time.perf_counter() - t0) * 1000.0
            if not sanitize_user_text(transcript):
                raise ValueError("ASR returned an empty transcript from the provided audio.")
            return self.run_text(
                transcript=transcript,
                synthesize_audio=synthesize_audio,
                tts_out_dir=tts_out_dir,
                tts_voice=tts_voice,
                asr_ms=asr_ms,
            )

        # Round-2 E5 Whisper K-best selective abstention (uniform hypothesis agreement)
        transcribe_nbest_fn = getattr(self.asr, "transcribe_nbest", None)
        if not callable(transcribe_nbest_fn):
            raise RuntimeError(
                f"ASR backend {type(self.asr).__name__} does not support transcribe_nbest()."
            )
        with self._inference_lock:
            raw_hyps = list(transcribe_nbest_fn(audio_16k, sample_rate=sr, num_beams=int(num_beams)))
        asr_ms = (time.perf_counter() - t0) * 1000.0

        sanitized_hyps = [sanitize_user_text(h) for h in raw_hyps]
        if not any(sanitized_hyps):
            raise ValueError("ASR N-best returned only empty transcripts from the provided audio.")

        from src.evals.nbest_abstention import (
            ABSTAIN_CLARIFY_REPLY,
            _default_abstain_missing,
            aggregate_nbest_turn1_votes,
        )

        t_start = time.perf_counter()
        # Deduplicate identical hypotheses before running SLM Turn 1, then expand for exact K-beam voting
        t1 = time.perf_counter()
        t1_cache: Dict[str, str] = {}
        raw_t1_list: List[str] = []
        with self._inference_lock:
            for hyp in sanitized_hyps:
                if hyp not in t1_cache:
                    msgs = [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": hyp},
                    ]
                    t1_cache[hyp] = self.slm.generate_turn(msgs, max_new_tokens=SLM_TURN_MAX_NEW_TOKENS) if hyp else ""
                raw_t1_list.append(t1_cache[hyp])
        slm_turn1_ms = (time.perf_counter() - t1) * 1000.0

        vote = aggregate_nbest_turn1_votes(raw_t1_list, weighting="uniform")
        agreement = float(vote["call_agreement"])
        gate_passed = bool(vote["consensus_valid_call"]) and (agreement >= float(abstention_threshold))

        if not gate_passed:
            abstain_tc = {"intent": "clarify", "missing": _default_abstain_missing(vote["consensus_tc"])}
            abstain_raw_t1 = f"{format_tool_call_tag(abstain_tc)}\n{ABSTAIN_CLARIFY_REPLY}"
            top_clean = sanitized_hyps[0] or next(h for h in sanitized_hyps if h)
            return self._finish_from_turn1(
                clean_transcript=top_clean,
                raw_turn1=abstain_raw_t1,
                slm_turn1_ms=slm_turn1_ms,
                t_start=t_start,
                synthesize_audio=synthesize_audio,
                tts_out_dir=tts_out_dir,
                tts_voice=tts_voice,
                asr_ms=asr_ms,
                nbest_hypotheses=sanitized_hyps,
                nbest_agreement=agreement,
                nbest_abstained=True,
            )

        cons_rank = int(vote["consensus_rank"])
        cons_transcript = sanitized_hyps[cons_rank] or sanitized_hyps[0] or next(h for h in sanitized_hyps if h)
        return self._finish_from_turn1(
            clean_transcript=cons_transcript,
            raw_turn1=str(vote["consensus_raw_turn1"]),
            slm_turn1_ms=slm_turn1_ms,
            t_start=t_start,
            synthesize_audio=synthesize_audio,
            tts_out_dir=tts_out_dir,
            tts_voice=tts_voice,
            asr_ms=asr_ms,
            nbest_hypotheses=sanitized_hyps,
            nbest_agreement=agreement,
            nbest_abstained=False,
        )


def build_agent(
    mock: bool = False,
    whisper_model: str = DEFAULT_WHISPER_MODEL_ID,
    base_model: str = DEFAULT_SLM_BASE_ID,
    adapter_id: Optional[str] = DEFAULT_SLM_ADAPTER_ID,
    tts_voice: str = DEFAULT_TTS_VOICE,
    enable_tts: bool = False,
    device: str = "auto",
    dtype: str = "auto",
    load_in_4bit: bool = False,
    whisper_revision: Optional[str] = None,
    base_revision: Optional[str] = None,
    adapter_revision: Optional[str] = None,
) -> MarwariVoiceAgent:
    """Factory creating either an offline `--mock` pipeline or live HF Whisper + Gemma-3/Qwen3 pipeline."""
    tts: TTSBackend = EdgeTTSBackend(voice=tts_voice) if enable_tts else NullTTSBackend()
    if mock:
        return MarwariVoiceAgent(
            asr_backend=MockASRBackend(),
            slm_backend=MockSLMBackend(),
            tts_backend=tts,
        )
    return MarwariVoiceAgent(
        asr_backend=WhisperASRBackend(
            model_id=whisper_model,
            device=device,
            dtype=dtype,
            revision=whisper_revision,
        ),
        slm_backend=GemmaSLMBackend(
            base_model_id=base_model,
            adapter_id=adapter_id or None,
            device=device,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
            base_revision=base_revision,
            adapter_revision=adapter_revision,
        ),
        tts_backend=tts,
    )


def build_agent_from_preset(
    preset_key: str = "gemma_arm_d",
    whisper_model: str = DEFAULT_WHISPER_MODEL_ID,
    whisper_revision: Optional[str] = DEFAULT_WHISPER_REVISION,
    tts_voice: str = DEFAULT_TTS_VOICE,
    enable_tts: bool = False,
    device: str = "auto",
    dtype: str = "auto",
    load_in_4bit: bool = False,
) -> MarwariVoiceAgent:
    """Build a pinned final-product agent from `FINAL_PRODUCT_PRESETS`."""
    if preset_key not in FINAL_PRODUCT_PRESETS:
        raise ValueError(
            f"Unknown preset_key={preset_key!r}; valid presets: {sorted(FINAL_PRODUCT_PRESETS.keys())}"
        )
    cfg = FINAL_PRODUCT_PRESETS[preset_key]
    return build_agent(
        mock=False,
        whisper_model=whisper_model,
        whisper_revision=whisper_revision,
        base_model=str(cfg["base_model"]),
        base_revision=cfg.get("base_revision"),
        adapter_id=cfg.get("adapter_id"),
        adapter_revision=cfg.get("adapter_revision"),
        tts_voice=tts_voice,
        enable_tts=enable_tts,
        device=device,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Marwari Farmer Voice Agent pipeline from CLI.")
    p.add_argument("--mock", action="store_true", help="Use offline mock ASR/SLM/TTS backends (instant CPU check).")
    p.add_argument("--text", type=str, default=None, help="Run directly on a Devanagari / noisy-ASR transcript.")
    p.add_argument("--audio", type=str, default=None, help="Path to an audio file (.wav/.flac/.mp3).")
    p.add_argument("--whisper-model", type=str, default=DEFAULT_WHISPER_MODEL_ID)
    p.add_argument("--base-model", type=str, default=DEFAULT_SLM_BASE_ID)
    p.add_argument(
        "--adapter",
        type=str,
        default=DEFAULT_SLM_ADAPTER_ID,
        help="HF repo or local path to LoRA adapter (pass '' for zero-shot base model before P3a completes).",
    )
    p.add_argument(
        "--tts",
        action="store_true",
        help="Opt-in external Microsoft edge-tts synthesis (sends reply text externally; OFF by default).",
    )
    p.add_argument("--no-tts", action="store_true", help="Keep TTS disabled (default).")
    p.add_argument("--tts-voice", type=str, default=DEFAULT_TTS_VOICE)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    p.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load Gemma-3-4B in 4-bit NF4 (bitsandbytes, ~3 GB VRAM) for 15 GB GPUs such as Google Colab T4.",
    )
    p.add_argument("--json", action="store_true", help="Print full structured trace as JSON.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.text and not args.audio:
        args.text = "आज ना गोर मंडी में जी रा रो भाओ कतरो है सा"

    use_tts = bool(args.tts and not args.no_tts)
    agent = build_agent(
        mock=args.mock,
        whisper_model=args.whisper_model,
        base_model=args.base_model,
        adapter_id=args.adapter or None,
        tts_voice=args.tts_voice,
        enable_tts=use_tts,
        device=args.device,
        dtype=args.dtype,
        load_in_4bit=bool(args.load_in_4bit),
    )
    if args.audio:
        trace = agent.run_audio(args.audio, synthesize_audio=use_tts, tts_voice=args.tts_voice)
    else:
        trace = agent.run_text(args.text, synthesize_audio=use_tts, tts_voice=args.tts_voice)

    if args.json:
        print(json.dumps(trace.to_dict(), ensure_ascii=False, indent=2))
        return

    print(f"Data Source: {trace.data_source} (NOT live mandi/IMD APIs)")
    print(f"Transcript : {trace.transcript} (SFR={trace.transcript_sfr:.2%})")
    print(
        f"Intent     : {trace.intent} | schema_valid={trace.schema_valid} | "
        f"grounding={trace.grounding_status.upper()}"
    )
    print(f"Tool Call  : {json.dumps(trace.tool_call, ensure_ascii=False)}")
    if trace.tool_result is not None:
        print(f"Tool Result: {json.dumps(trace.tool_result, ensure_ascii=False)}")
    print(f"Reply      : {trace.reply_text} ({trace.reply_word_count} words)")
    if trace.rejected_reply_text:
        print(f"Withheld!  : {trace.rejected_reply_text}")
    if trace.grounding_errors:
        print(f"Grounding! : {trace.grounding_errors}")
    if trace.tts_audio_path:
        print(f"TTS Audio  : {trace.tts_audio_path}")
    elif trace.tts_warning:
        print(f"TTS Note   : {trace.tts_warning}")
    print(
        f"Latency ms : ASR={trace.asr_ms} | T1={trace.slm_turn1_ms} | "
        f"Tool={trace.tool_ms} | T2={trace.slm_turn2_ms} | TTS={trace.tts_ms} | Total={trace.total_ms}"
    )


if __name__ == "__main__":
    main()
