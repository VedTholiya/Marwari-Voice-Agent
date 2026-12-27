"""Offline CPU unit, statistical, anti-leakage, and HF-decode regression tests for Phase P4."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest
import soundfile as sf

from src.data.synth_farmer import DEFAULT_GOLD_JSONL
from src.demo.agent_pipeline import format_tool_call_tag
from src.evals.judge_72b import (
    FEWSHOT_REF_MSGS,
    GEMMA_ARMS,
    bootstrap_kappa_ci,
    calibrate_human_vs_judge,
    cohens_kappa,
    parse_judge_json,
    run_72b_reference_and_judge,
)
from src.evals.run_eval_suite import (
    _decode_hf_audio_entry_soundfile,
    build_head_to_head_comparisons,
    evaluate_asr_stratified,
    evaluate_slm_arm_on_records,
    exact_mcnemar_pvalue,
    generate_markdown_report,
    gold_row_to_eval_record,
    holm_bonferroni_adjust,
    load_gold_dataset_with_audio,
    paired_asr_bootstrap_ci,
    paired_bootstrap_ci,
    rms_normalize_audio,
    select_stratified_latency_sample,
    verify_zero_gold_leakage_full,
)
from src.evals.tools_mock import execute_tool_call
from src.slm.grpo_gemma import _resolve_stop_ids
from src.slm.rewards import score_rollout
from src.slm.sft_gemma import load_jsonl


def _oracle_reply_for_gold(rec: Dict[str, Any]) -> str:
    """Build a valid grounded Devanagari Marwari reply for any of the 100 Gold prompts (Claude B2 oracle check!)."""
    intent = rec["intent"]
    tr = rec["tool_result"]
    tc = rec["tool_call"]
    if intent == "mandi_price":
        q = tr["quotes"][0]
        if "modal_price" in q:
            extra = f" जो {tc['threshold']} से तुलना में है" if "threshold" in tc else ""
            return f"<reply>आज मंडी में फसल रो ताजा भाव {q['modal_price']} रुपया प्रति क्विंटल है{extra} सा।</reply>"
        return f"<reply>आज फसल रो न्यूनतम समर्थन मूल्य {q['msp_inr_per_qtl']} रुपया प्रति क्विंटल है सा।</reply>"
    if intent == "weather_forecast":
        extra = f" जो {tc['threshold_c']} डिग्री से तुलना में है" if "threshold_c" in tc else ""
        return (
            f"<reply>आज जिले में न्यूनतम तापमान {tr['min_temp_c']} अर अधिकतम तापमान "
            f"{tr['max_temp_c']} डिग्री रहसी{extra} सा।</reply>"
        )
    if intent == "govt_scheme":
        nums = [
            str(int(v) if float(v).is_integer() else v)
            for k, v in tr.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("day_offset", "forecast_days")
        ]
        if nums:
            return f"<reply>इस सरकारी योजना के तहत {nums[0]} री पात्रता अर ई-मित्र पोर्टल पे ऑनलाइन आवेदन सुविधा है सा।</reply>"
        return "<reply>इस सरकारी योजना खातिर आधार अर बैंक खाता के साथ ई-मित्र पोर्टल पे ऑनलाइन आवेदन कर सको सा।</reply>"
    if intent == "crop_advisory":
        adv = tr["advisories"][0]
        nums = [
            str(int(v) if float(v).is_integer() else v)
            for v in adv.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if nums:
            return f"<reply>फसल खातिर {nums[0]} री सही मात्रा के साथ समय पे छिड़काव अर सिंचाई करजो सा।</reply>"
        return "<reply>फसल री सुरक्षा खातिर सही दवाई रो छिड़काव अर बुवाई उपचार करजो सा।</reply>"
    if intent == "clarify":
        return "<reply>कृपया बताओ सा आपणे कुणसी फसल, मंडी, जिला या योजना री जानकारी चाहीजै?</reply>"
    return "<reply>माफ करजो सा मैं केवल खेती, मंडी भाव, मौसम अर सरकारी योजना री जानकारी दे सकूं हूं।</reply>"


def test_gold_100_oracle_100_of_100_and_frozen_equivalence_and_turn2_boundary():
    assert DEFAULT_GOLD_JSONL.exists()
    raw_rows = load_jsonl(DEFAULT_GOLD_JSONL)
    assert len(raw_rows) == 100
    gold_recs = [gold_row_to_eval_record(r) for r in raw_rows]

    # 1. Claude B2 requirement: Oracle call + grounded reply MUST score 100/100 on Gold-100!
    passed_core = 0
    for rec in gold_recs:
        tc_tag = format_tool_call_tag(rec["tool_call"])
        rep_tag = _oracle_reply_for_gold(rec)
        if rec["intent"] in ("mandi_price", "weather_forecast", "govt_scheme", "crop_advisory"):
            bd = score_rollout(tc_tag, rep_tag, rec["tool_call"], rec["clean_text"], rec["tool_result"], core_slots_only=True)
        else:
            bd = score_rollout(f"{tc_tag}\n{rep_tag}", "", rec["tool_call"], rec["clean_text"], None, core_slots_only=True)
        assert bd.task_success, f"Oracle failed on {rec['id']} ({rec['intent']}): {bd}"
        passed_core += 1
    assert passed_core == 100

    # 2. Claude B2 / Codex M6: gold_023 (`period="last_week"`) MUST NOT pass if model predicts plain `day="today"`!
    g23 = next(r for r in gold_recs if r["id"] == "gold_023")
    bd_wrong_period = score_rollout(
        '<tool_call>{"intent":"mandi_price","crop":"guar","mandi":"barmer","day":"today"}</tool_call>',
        _oracle_reply_for_gold(g23),
        g23["tool_call"],
        g23["clean_text"],
        g23["tool_result"],
        core_slots_only=True,
    )
    assert bd_wrong_period.task_success is False and bd_wrong_period.slot_f1 < 1.0

    # 3. Claude B2: gold_061 (`season="rabi", query="premium"`) matches P2-trained `query="premium_rabi"`!
    g61 = next(r for r in gold_recs if r["id"] == "gold_061")
    bd_pmfby = score_rollout(
        '<tool_call>{"intent":"govt_scheme","scheme":"pmfby","query":"premium_rabi"}</tool_call>',
        "<reply>रबी फसल बीमा में किसान ने केवल 1.5 प्रतिशत प्रीमियम देणो पड़ै है सा।</reply>",
        g61["tool_call"],
        g61["clean_text"],
        execute_tool_call({"intent": "govt_scheme", "scheme": "pmfby", "query": "premium_rabi"}),
        core_slots_only=True,
    )
    assert bd_pmfby.task_success is True

    # 4. Codex M7: Turn 2 extraneous trailing `<tool_call>{}</tool_call>` MUST fail protocol_complete & task_success!
    g01 = gold_recs[0]
    bd_trail = score_rollout(
        format_tool_call_tag(g01["tool_call"]),
        _oracle_reply_for_gold(g01) + '<tool_call>{"intent":"out_of_scope"}</tool_call>',
        g01["tool_call"],
        g01["clean_text"],
        g01["tool_result"],
        core_slots_only=True,
    )
    assert bd_trail.protocol_complete is False and bd_trail.task_success is False

    # 5. Full zero-leakage check covers train + synth_test + 6-intent FEWSHOT_REF_MSGS
    fewshot_users = [m["content"] for m in FEWSHOT_REF_MSGS if m["role"] == "user" and "<tool_result>" not in m["content"]]
    rep = verify_zero_gold_leakage_full(
        gold_recs,
        [{"id": "tr_1", "clean_text": "सीकर में आज सरसों रो भाव बताओ भाई", "noisy_asr": "सीकर में सरसो भाव"}],
        synth_test_records=[{"id": "st_1", "clean_text": "कोटा मंडी में सोयाबीन रो भाव", "noisy_asr": ""}],
        extra_texts=fewshot_users,
        min_train_rows=1,
        min_synth_test_rows=1,
    )
    assert rep["leakage_hits"] == 0 and rep["checked_extra_prompts"] == 6

    # Empty train_records fails closed (Codex M4)
    with pytest.raises(RuntimeError, match="train_records"):
        verify_zero_gold_leakage_full(gold_recs, [], min_train_rows=1)


def test_hf_audio_decode_without_torchcodec_and_real_gemma_stop_ids(tmp_path: Path):
    # Test SoundFile decoding of HF `Audio(decode=False)` bytes dict (no torchcodec needed — B1/B2!)
    buf = io.BytesIO()
    wav_48k = 0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(48000) / 48000.0).astype(np.float32)
    sf.write(buf, wav_48k, 48000, format="WAV")
    mono, sr = _decode_hf_audio_entry_soundfile({"bytes": buf.getvalue(), "path": "gold_001.wav"}, "gold_001")
    assert sr == 16000 and abs(len(mono) - 16000) <= 2 and np.isfinite(mono).all()

    # Peak-limited RMS normalization lifts quiet -48 dBFS audio cleanly to -18 dBFS without clipping, leaves silence untouched
    quiet = (0.0056 * np.sin(2.0 * np.pi * 440.0 * np.arange(16000) / 16000.0)).astype(np.float32)  # ~-48 dBFS RMS
    normed, rms_st = rms_normalize_audio(quiet, target_dbfs=-18.0, peak_limit=0.95)
    assert abs(rms_st["achieved_rms_dbfs"] - (-18.0)) < 0.2 and float(np.max(np.abs(normed))) <= 0.95
    assert rms_st["peak_limited"] is False and rms_st["gain_db"] > 25.0
    sil_out, sil_st = rms_normalize_audio(np.zeros(1600, dtype=np.float32))
    assert float(np.max(np.abs(sil_out))) == 0.0 and sil_st["gain_db"] == 0.0

    # Test real cached Gemma-3 tokenizer stop-ID helper (prevents Codex B1 crash!)
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-it", local_files_only=True)
    except OSError:
        pytest.skip("google/gemma-3-4b-it tokenizer not cached locally")
    stop_ids = _resolve_stop_ids(tok)
    assert stop_ids and tok.eos_token_id in stop_ids and tok.convert_tokens_to_ids("<end_of_turn>") in stop_ids


def test_statistics_mcnemar_precision_holm_asr_bootstrap_and_degenerate_kappa():
    # Exact McNemar full precision: 22 unanimous wins -> 2 * 2^-22 = 4.76837158e-7 (never rounded to 0.0!)
    mc22 = exact_mcnemar_pvalue([False] * 22, [True] * 22)
    assert mc22["p_value"] > 0.0 and abs(mc22["p_value"] - (2.0 * (2.0 ** -22))) < 1e-12

    # Holm-Bonferroni step-down adjustment
    adj = holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-9 and abs(adj["c"] - 0.06) < 1e-9 and abs(adj["b"] - 0.06) < 1e-9

    # Paired bootstrap raises on length mismatch, returns None on empty
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 0.0], [1.0])
    assert paired_bootstrap_ci([], [])["delta"] is None

    # Paired Layer-1 ASR bootstrap CI
    gold_pair = [
        {"id": "g1", "clean_text": "नागौर मंडी में जीरा रो भाव बताओ", "domain_entities": ["नागौर", "जीरा"]},
        {"id": "g2", "clean_text": "जोधपुर में मौसम कैसो रहसी", "domain_entities": ["जोधपुर", "मौसम"]},
    ]
    asr_ci = paired_asr_bootstrap_ci(
        gold_pair,
        ["ना गोर मंडी में बा जरा रो भाओ बताओ", "जोध पुर में मो सम केसो रेसी"],
        ["नागौर मंडी में जीरा रो भाव बताओ", "जोधपुर में मौसम कैसो रहसी"],
        n_boot=200,
        seed=42,
    )
    assert asr_ci["wer_delta_p1_minus_zs"]["delta"] < 0.0 and asr_ci["deer_delta_p1_minus_zs"]["delta"] < 0.0

    # Degenerate constant kappa MUST return None (never 1.0! — Claude M4 / Codex M8)
    k_deg = cohens_kappa([1, 1, 1, 1], [1, 1, 1, 1], labels=[0, 1])
    assert k_deg["kappa"] is None and k_deg["undefined_reason"] == "zero_expected_disagreement"
    assert cohens_kappa([], [])["kappa"] is None

    # Non-degenerate kappa + Gold-ID cluster bootstrap
    ya = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    yb = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    clusters = [f"gold_{i % 25:03d}" for i in range(50)]
    k_cl = bootstrap_kappa_ci(ya, yb, labels=[0, 1], cluster_ids=clusters, n_boot=300, seed=7)
    assert abs(k_cl["kappa"] - 0.40) < 1e-4 and k_cl["bootstrap_mode"] == "clustered_by_gold_id"
    assert k_cl["ci_low"] <= k_cl["kappa"] <= k_cl["ci_high"]


def test_cardinality_enforcement_stratified_latency_and_head_to_head():
    raw_rows = load_jsonl(DEFAULT_GOLD_JSONL)
    gold_recs = [gold_row_to_eval_record(r) for r in raw_rows]
    # Stratified latency sample of 24 items MUST cover all 6 intents (not just first 20 mandi_price!)
    sample_24 = select_stratified_latency_sample(gold_recs, max_samples=24)
    assert len(sample_24) == 24
    assert len({r["intent"] for r in sample_24}) == 6

    # Short generator output MUST raise RuntimeError (no silent zip truncation — Codex M1!)
    sub = gold_recs[:2]
    for r in sub:
        r["p1_asr"] = r["clean_text"]
    with pytest.raises(RuntimeError, match="returned 1 outputs for 2 prompts"):
        evaluate_slm_arm_on_records(sub, "p1_asr", lambda msgs, max_new_tokens=192: ["only_one"], batch_size=4)

    # Population mismatch in head-to-head MUST raise ValueError (Codex M1!)
    def _ok_gen(msgs, max_new_tokens=192):
        return ['<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ करजो सा खेती री जानकारी।</reply>'] * len(msgs)

    _, tr1 = evaluate_slm_arm_on_records(sub, "p1_asr", _ok_gen, batch_size=4)
    _, tr2 = evaluate_slm_arm_on_records(sub[:1], "p1_asr", _ok_gen, batch_size=4)
    with pytest.raises(ValueError, match="Population mismatch"):
        build_head_to_head_comparisons({"clean_sft": tr1, "noisy_sft": tr2}, pairs=(("clean_sft", "noisy_sft"),))


def test_strict_judge_parser_retry_completeness_gate_and_distinct_gold_human_csv(tmp_path: Path):
    # Rejects duplicate JSON keys, surrounding prose, and empty rationale (Codex Minor)
    assert parse_judge_json(
        '{"task_correct":0,"task_correct":1,"grounding_ok":1,"marwari_naturalness":4,"concise_voice_ready":1,"error_category":"ok","short_rationale":"test ok"}'
    )[0] is None
    assert parse_judge_json(
        'Sure! {"task_correct":1,"grounding_ok":1,"marwari_naturalness":5,"concise_voice_ready":1,"error_category":"ok","short_rationale":"ok"}'
    )[0] is None
    assert parse_judge_json(
        '{"task_correct":1,"grounding_ok":1,"marwari_naturalness":5,"concise_voice_ready":1,"error_category":"ok","short_rationale":""}'
    )[0] is None

    # Build 4 whitelisted Gemma arms across 8 distinct Gold IDs (2 per intent) + 1 stray Qwen file (MUST be ignored!)
    eval_dir = tmp_path / "p4a"
    eval_dir.mkdir()
    tr_mandi = execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"})
    for arm in GEMMA_ARMS:
        rows = []
        for idx in range(1, 9):
            ok_arm = arm in ("noisy_sft", "noisy_sft_rl") or (arm == "clean_sft" and idx % 2 == 0)
            rows.append(
                {
                    "id": f"gold_{idx:03d}",
                    "speaker_id": "spk_01",
                    "intent": "mandi_price" if idx <= 4 else "out_of_scope",
                    "difficulty": "clean_core",
                    "ref_text": f"query {idx}",
                    "input_text": f"noisy {idx}",
                    "gold_tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}
                    if idx <= 4
                    else {"intent": "out_of_scope", "reason": "sports"},
                    "pred_turn1": '<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>'
                    if ok_arm
                    else '<tool_call>{"intent":"clarify","missing":["crop"]}</tool_call>\n<reply>कोणसी फसल?</reply>',
                    "actual_tool_result": tr_mandi if ok_arm else None,
                    "pred_turn2": "<reply>आज नागौर मंडी में जीरा रो भाव 24500 रुपया प्रति क्विंटल है।</reply>" if ok_arm else "",
                    "breakdown_core": {
                        "task_success": ok_arm,
                        "grounded": ok_arm,
                        "raw_factual_grounded": True,
                        "voice_style_ok": True,
                    },
                }
            )
        (eval_dir / f"gold_p1_predictions_{arm}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8"
        )
    # Stray Qwen file MUST be ignored by explicit allowlist (Codex M3 / Claude m6!)
    (eval_dir / "gold_p1_predictions_qwen72b_fewshot_ref.jsonl").write_text('{"id":"bad"}\n', encoding="utf-8")

    # Judge returns 1 malformed response on first call -> retry fixes it cleanly!
    seen_calls = {"n": 0}

    def _retry_judge(batch_msgs: Sequence[Sequence[Dict[str, str]]], max_new_tokens: int = 256, json_schema=None) -> List[str]:
        seen_calls["n"] += 1
        outs = []
        for idx, msgs in enumerate(batch_msgs):
            u = msgs[-1]["content"]
            for arm in GEMMA_ARMS:
                assert arm not in u
            if seen_calls["n"] == 1 and idx == 0:
                outs.append("MALFORMED PROSE OUTPUT")
                continue
            is_bad = "clarify" in u
            outs.append(
                json.dumps(
                    {
                        "task_correct": 0 if is_bad else 1,
                        "grounding_ok": 1,
                        "marwari_naturalness": 3 if is_bad else 5,
                        "concise_voice_ready": 1,
                        "error_category": "wrong_intent" if is_bad else "ok",
                        "short_rationale": "Checked deterministically in test.",
                    }
                )
            )
        return outs

    out_dir = tmp_path / "p4b"
    rep = run_72b_reference_and_judge(
        eval_dir, out_dir, _retry_judge, gold_items_with_asr=None, judge_model_id="custom/qwen72b", seed=42, human_sheet_n=8
    )
    assert rep["judge_model"] == "custom/qwen72b"
    assert rep["arms_judged"] == sorted(GEMMA_ARMS)
    assert rep["judge_summary"]["parse_ok_rate"] == 1.0 and seen_calls["n"] == 2
    assert (out_dir / "private_key_map" / "judge_blind_key_map.json").exists()

    # Human calibration sheet MUST contain 8 DISTINCT Gold IDs (1 arm per Gold ID, 2 per arm!)
    csv_p = out_dir / "human_calibration_100.csv"
    rows_csv = list(csv.DictReader(csv_p.open("r", encoding="utf-8", newline="")))
    assert len(rows_csv) == 8
    assert len({r["gold_id"] for r in rows_csv}) == 8

    # Fill ratings & verify independent-axis calibration (even if task_correct is blank on one row, naturalness still counts!)
    for i, r in enumerate(rows_csv):
        is_bad = "clarify" in r["pred_turn1"]
        r["human_task_correct"] = "" if i == 0 else ("0" if is_bad else "1")
        r["human_grounding_ok"] = "1"
        r["human_naturalness_1_5"] = "3" if is_bad else "5"
    with open(csv_p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    cal = calibrate_human_vs_judge(
        csv_p, out_dir / "judge_verdicts.jsonl", key_map_path=out_dir / "private_key_map" / "judge_blind_key_map.json", seed=42
    )
    assert cal["paired_task_count"] == 7 and cal["paired_naturalness_count"] == 8
    # All grounding_ok == 1 -> degenerate kappa MUST be None (not 1.0!)
    assert cal["grounding_ok_kappa"]["kappa"] is None


def test_fail_closed_canonical_gold_100_guard_rejects_partial_or_fake_ids(tmp_path: Path):
    raw = load_jsonl(DEFAULT_GOLD_JSONL)[:2]
    jsonl_p = tmp_path / "gold.jsonl"
    (tmp_path / "audio").mkdir()
    for r in raw:
        sf.write(str(tmp_path / r["audio_file"]), np.zeros(16000, dtype=np.float32), 16000)
    jsonl_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Fail-closed Gold-100 guard failed"):
        load_gold_dataset_with_audio(gold_local_jsonl=str(jsonl_p), require_full_gold=True)

    items, wavs, meta = load_gold_dataset_with_audio(gold_local_jsonl=str(jsonl_p), require_full_gold=False)
    assert len(items) == 2 and meta["is_complete_gold_100"] is False
    # Partial preview report title MUST clearly warn NOT FINAL
    md = generate_markdown_report(
        {"gold_meta": meta, "leakage_audit": {"leakage_hits": 0}, "layer1_asr": {}, "layer2_slm": {}}
    )
    assert "PREVIEW" in md and "NOT FINAL" in md
