"""
Comprehensive Offline CPU Verification & Adversarial Regression Suite for Round-2 Controlled Experiments.

Directly codifies EVERY counterexample raised by independent Codex and Claude pre-MI300X audits:
  1. Blind Diff-in-Diff CI, text firewall, and strict bool/float type validation (Codex m5).
  2. Closed-catalog Fuzzy Gazetteer recovery, OOS/clarify FPs, and evaluation_mode labeling (Codex m3).
  3. Full VAANI speakerID join verifier rejecting placeholders & basename collisions (Codex m1).
  4. Arm C fail-closed retry, decimal preservation (1.5 / 7.5), numeric protection (Codex B1, M1).
  5. Arm D/F multi-slot & advisory-issue destruction + stricter 0.65 similarity + order-independent relabeling (Codex B2, M2; Claude B3).
  6. P2-v2 weather semantic split isolation + Gate-8 accept/reject probes for every v2 slot + Dev-60 exclusion (Codex B3, M4; Claude B2).
  7. Cross-family Qwen3-4B exact per-turn masking (fake + real cached tokenizer), relabeled clean refusal, semantic weather disjointness (Codex M3, B3).
  8. Dev-60 builder fail-closed train requirement & two-way recorder repo guard (Codex m2; Claude Minor).
  9. Whisper 5-best oracle (empty rank-0 preserved), winning-call entity_agreement, Turn-1 wrong_action, actual scored abstention, and Gold curve suppression (Codex B5, M6, M7; Claude Majors 16-18).
 10. Repaired 6-shot Qwen2.5-72B full schema sync, constrained JSON formatting, fail-closed constraint guards, and all-6-intent synth receipt (Codex M5; Claude Majors 11-14).
 11. run_r2_eval frozen scorer SHA-256 verification, strict 19-arm Gold manifest, fail-closed Dev/72B receipts, synth_val fallback, and full Clean/ASR/E4/E5 Holm-Bonferroni suite (Codex B5, B6, M8, M9; Claude B4, Majors 5, 19, 20).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch
import torch.nn as nn

from src.data.dev60_prep import build_dev60_prompts_from_val
from src.data.gold_recorder_app import DEFAULT_REPO, create_app
from src.data.round2_noise import (
    RealisticVAANINoiseModel,
    _relabel_row_to_clarify,
    apply_matched_random_devanagari_edits,
    build_matched_random_noise_dataset,
    build_realistic_vaani_noise_dataset,
    detect_destroyed_slots_all,
)
from src.data.synth_farmer import (
    DisjointSplitPartitioner,
    GoldLeakageGuard,
    parse_args as synth_parse_args,
    run_synth_pipeline,
    verify_query_matches_tool_call,
)
from src.data.vaani_speaker_verify import verify_speaker_join
from src.evals.fuzzy_gazetteer import FuzzyGazetteer, evaluate_gazetteer_on_records, tune_gazetteer_on_val
from src.evals.judge_72b import (
    FEWSHOT_SCHEMA_ADDENDUM,
    FEWSHOT_TURN1_JSON_SCHEMA,
    FEWSHOT_TURN2_JSON_SCHEMA,
    VLLM72BBackend,
    format_structured_72b_output,
    make_repaired_72b_fewshot_generator,
    strip_qwen_chat_framing,
    validate_72b_ref_on_synth,
)
from src.evals.nbest_abstention import (
    aggregate_nbest_turn1_votes,
    evaluate_nbest_oracle_entity_recovery,
    evaluate_nbest_slm_and_abstention,
    softmax_beam_weights,
)
from src.evals.round2_diagnostics import (
    load_blind_score_rows,
    paired_did_bootstrap_ci,
    reconcile_clean_vs_asr_quadrants,
)
from src.evals.run_r2_eval import (
    EXPECTED_R2_GOLD_ARMS,
    PINNED_GEMMA_BASE,
    PINNED_GEMMA_REV,
    PINNED_P2_V1_REV,
    PINNED_QWEN3_BASE,
    PINNED_QWEN3_REV,
    PINNED_R1_METRICS_SHA256,
    PINNED_R1_TRAIN_TARGETS_SHA256,
    PINNED_R1_VAL_TARGETS_SHA256,
    _compute_eval_input_fingerprint,
    _try_load_resumed_arm,
    compute_multiseed_arm_comparison,
    load_synth_val_dataset,
    merge_e4_72b_into_r2_summary,
    run_round2_evaluation,
    validate_72b_synth_receipt,
    validate_arm_manifest,
    validate_dev_abstention_receipt,
    validate_dev_selection_receipt,
    verify_frozen_scorer_hashes,
    verify_strict_gold_adapter_provenance,
)
from src.evals.tools_mock import ADVISORY_TABLE, execute_tool_call, format_tool_result, validate_tool_call_schema
from src.slm.eval_sft import TURN1_MAX_NEW_TOKENS, TURN2_MAX_NEW_TOKENS
from src.slm.grpo_gemma import _resolve_stop_ids
from src.slm.sft_gemma import (
    TWO_STEP_SYSTEM_PROMPT,
    FarmerSFTDataset,
    _assert_train_val_disjoint,
    _validate_split_records,
    build_gemma_lora_config,
    build_sft_examples_for_dialogue,
    build_two_step_messages,
    resolve_chat_template_policy,
)


# ---- 1. Blind Diff-in-Diff CI, Text Firewall & Strict Types (Codex m5) ----


def test_blind_did_math_firewall_and_strict_types(tmp_path: Path) -> None:
    a_clean = [1, 1, 1, 1, 0, 0, 0, 0]
    a_asr = [1, 0, 0, 0, 0, 0, 0, 0]
    b_clean = [1, 1, 1, 1, 1, 1, 0, 0]
    b_asr = [1, 1, 1, 1, 1, 0, 0, 0]
    res = paired_did_bootstrap_ci(a_clean, a_asr, b_clean, b_asr, n_boot=500, seed=42)
    assert res["clean_delta_b_minus_a"] == pytest.approx(0.25, abs=1e-4)
    assert res["asr_delta_b_minus_a"] == pytest.approx(0.50, abs=1e-4)
    assert res["did"] == pytest.approx(0.25, abs=1e-4)
    assert res["ci_low"] <= res["did"] <= res["ci_high"]

    p = tmp_path / "preds.jsonl"
    row = {
        "id": "gold_001",
        "intent": "mandi_price",
        "speaker_id": "spk_01",
        "difficulty": "clean_core",
        "ref_text": "SECRET_GOLD_PROMPT",
        "input_text": "SECRET_ASR_TRANSCRIPT",
        "pred_turn1": "SECRET_TURN1",
        "pred_turn2": "SECRET_TURN2",
        "gold_tool_call": {"intent": "mandi_price", "crop": "jeera"},
        "breakdown_core": {
            "task_success": True,
            "slot_f1": 1.0,
            "key_entities_match": True,
            "intent_match": True,
            "schema_valid": True,
            "slot_exact": True,
            "raw_factual_grounded": True,
            "voice_style_ok": True,
        },
        "breakdown_all_slots": {"task_success": True},
    }
    p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded = load_blind_score_rows(p)
    rec = loaded["gold_001"]
    assert "SECRET_" not in json.dumps(rec)
    for forbidden in ("ref_text", "input_text", "pred_turn1", "pred_turn2", "gold_tool_call"):
        assert forbidden not in rec

    # Codex m5: string "false" must NEVER silently evaluate as True!
    bad_p = tmp_path / "bad_preds.jsonl"
    bad_row = json.loads(json.dumps(row))
    bad_row["breakdown_core"]["task_success"] = "false"
    bad_p.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        load_blind_score_rows(bad_p)

    # Missing required field must also fail closed
    miss_p = tmp_path / "miss_preds.jsonl"
    miss_row = json.loads(json.dumps(row))
    del miss_row["breakdown_core"]["slot_f1"]
    miss_p.write_text(json.dumps(miss_row) + "\n", encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        load_blind_score_rows(miss_p)

    # Codex m5: NaN / Inf floats must fail closed!
    nan_p = tmp_path / "nan_preds.jsonl"
    nan_row = json.loads(json.dumps(row))
    nan_row["breakdown_core"]["slot_f1"] = float("nan")
    nan_p.write_text(json.dumps(nan_row) + "\n", encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        load_blind_score_rows(nan_p)

    clean_rows = {
        "1": {**rec, "intent": "mandi_price", "task_core": True},
        "2": {**rec, "intent": "mandi_price", "task_core": True},
        "3": {**rec, "intent": "govt_scheme", "task_core": False, "slot_exact_core": False},
        "4": {**rec, "intent": "clarify", "task_core": False, "key_entity": False},
    }
    asr_rows = {
        "1": {**rec, "intent": "mandi_price", "task_core": True},
        "2": {**rec, "intent": "mandi_price", "task_core": False, "key_entity": False},
        "3": {**rec, "intent": "govt_scheme", "task_core": True},
        "4": {**rec, "intent": "clarify", "task_core": False, "key_entity": False},
    }
    q = reconcile_clean_vs_asr_quadrants(clean_rows, asr_rows)
    assert q["quadrants"] == {"pass_both": 1, "pass_clean_fail_asr": 1, "fail_clean_pass_asr": 1, "fail_both": 1}
    assert q["total_clean_fail"] == 2 and q["total_asr_fail"] == 2
    assert q["actionable_subset"] == {"n": 3, "clean_pass": 2, "asr_pass": 2}


# ---- 2. Closed-Catalog Fuzzy Gazetteer Baseline (Codex m3) ----


def test_fuzzy_gazetteer_recovery_and_oos_fp_accounting() -> None:
    gz = FuzzyGazetteer(min_sim=0.78, min_margin=0.02, use_phonetic_fold=True)
    assert {m.canonical for m in gz.extract_slot("आज ना गोर मंडी में जी रा रो भाव", "mandi")} == {"nagaur"}
    assert {m.canonical for m in gz.extract_slot("आज ना गोर मंडी में जी रा रो भाव", "crop")} == {"jeera"}
    assert {m.canonical for m in gz.extract_slot("पी एम किसान योजना में किस्त स्टेटस", "scheme")} == {"pm_kisan"}
    assert {m.canonical for m in gz.extract_slot("सरसो में चे पा लाग गयो है", "crop")} == {"sarson"}
    assert gz.extract_slot("आज रो मंडी भाव बताओ सा", "crop") == []

    recs = [
        {"clean_text": "आज नागौर मंडी में जीरा रो भाव", "noisy_asr": "आज ना गोर मंडी में जी रा रो भाओ", "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}},
        {"clean_text": "आज रो मंडी भाव बताओ", "noisy_asr": "आज रो मंडी भाओ बताओ", "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]}},
        {"clean_text": "आज क्रिकेट मैच में कौन जीत्यो?", "noisy_asr": "आज क्रिकेट मेच में कोन जीत्यो", "tool_call": {"intent": "out_of_scope", "reason": "sports"}},
    ]
    res = evaluate_gazetteer_on_records(recs, "noisy_asr", gz)
    assert res["evaluation_mode"] == "intent_conditioned_closed_catalog_entity_extraction"
    assert res["action_key_entity_exact_acc"] == 1.0
    assert res["clarify_false_positive_rate"] == 0.0
    assert res["oos_false_positive_rate"] == 0.0
    tuned, trials = tune_gazetteer_on_val(recs, "noisy_asr", sim_grid=(0.74, 0.78), margin_grid=(0.02,))
    assert len(trials) == 2 and tuned.min_sim in (0.74, 0.78)


# ---- 3. Full VAANI speakerID Metadata Join Verifier (Codex m1) ----


def test_vaani_speaker_join_rejects_placeholders_and_collisions() -> None:
    parts = {
        "train": ["dir/clip_1.wav", "dir/clip_2.wav"],
        "validation": ["dir/clip_3.wav"],
        "test": ["dir/clip_4.wav"],
    }
    clean_meta = {"clip_1.wav": "spk_10", "clip_2.wav": "spk_11", "clip_3.wav": "spk_20", "clip_4.wav": "spk_30"}
    assert verify_speaker_join(parts, clean_meta)["speaker_disjoint_verified"] is True

    # Codex m1 counterexample: placeholder speaker IDs must NEVER verify!
    for placeholder in ("unknown", "NaN", "UNKNOWN_1", "none", "null", "pending", "  "):
        bad_meta = {**clean_meta, "clip_4.wav": placeholder}
        res = verify_speaker_join(parts, bad_meta)
        assert res["speaker_disjoint_verified"] is False, f"Accepted placeholder {placeholder!r}!"

    # Cross-partition basename collision must fail closed
    colliding_parts = {
        "train": ["a/same.wav"],
        "validation": ["b/same.wav"],
        "test": ["c/clip_4.wav"],
    }
    res_col = verify_speaker_join(colliding_parts, {"same.wav": "spk_10", "clip_4.wav": "spk_30"})
    assert res_col["speaker_disjoint_verified"] is False


# ---- 4. Arm C Fail-Closed & Decimal Preservation (Codex B1, M1) ----


def test_arm_c_fail_closed_and_decimal_preservation() -> None:
    class _AlwaysRejectGuard:
        def check(self, _text: str):
            return True, "forced_gold_reject"

    rng = random.Random(42)
    # Codex B1: exhausted retries with always-rejecting guard MUST fail closed (no unvalidated fallback!)
    with pytest.raises(RuntimeError, match="Fail-closed"):
        apply_matched_random_devanagari_edits(
            clean_text="आज 12 34 मंडी भाव",
            target_edits=3,
            op_weights=(0.64, 0.20, 0.16),
            tool_call={"intent": "clarify", "missing": ["crop", "mandi"]},
            rng=rng,
            gold_guard=_AlwaysRejectGuard(),
            max_attempts=8,
        )

    # Real P2 bug regression: decimal numbers like 1.5 and 7.5 must NEVER lose their decimal point!
    clean_dec = "राजस्थान तारबंदी योजना में पात्रता क्या है? मेरे पास 1.5 हेक्टेयर जमीन है, क्या सब्सिडी मिलेगी?"
    tc_dec = {"intent": "govt_scheme", "scheme": "tarbandi", "query": "eligibility", "land_ha": 1.5}
    corrupted, st = apply_matched_random_devanagari_edits(
        clean_text=clean_dec,
        target_edits=4,
        op_weights=(0.64, 0.20, 0.16),
        tool_call=tc_dec,
        rng=random.Random(7),
        max_attempts=24,
    )
    assert "1.5" in corrupted
    assert st["actual_edits"] >= 1


# ---- 5. Arm D/F Multi-Slot & Advisory Destruction + Order Independence (Codex B2, M2; Claude B3) ----


def test_arm_d_multi_slot_advisory_destruction_and_order_independence(tmp_path: Path) -> None:
    # Codex B2 & Claude B3 counterexample: BOTH crop AND mandi destroyed -> must NOT hallucinate mandi!
    tc_price = {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}
    destroyed, surviving, unsafe = detect_destroyed_slots_all("जीरा नागौर आज भाव", "आज भाव", tc_price)
    assert not unsafe
    assert set(destroyed) == {"crop", "mandi"}
    assert surviving == {}
    rec_base = {"id": "t1", "intent": "mandi_price", "clean_text": "जीरा नागौर आज भाव", "tool_call": tc_price}
    relab_row = _relabel_row_to_clarify(rec_base, destroyed, surviving, "आज भाव", 0.5, 0.5)
    assert relab_row["tool_call"] == {"intent": "clarify", "missing": ["crop", "mandi"]}
    assert "mandi" not in relab_row["tool_call"] and "crop" not in relab_row["tool_call"]
    assert relab_row["reply_text"].startswith("<reply>") and relab_row["reply_text"].endswith("</reply>")
    assert relab_row["arm_view_only"] == "noisy_asr"

    # Single destroyed crop with verified surviving mandi keeps ONLY the verified mandi
    d2, s2, u2 = detect_destroyed_slots_all("आज नागौर मंडी में जीरा रो भाव", "आज नागौर मंडी में भाव", tc_price)
    assert not u2 and d2 == ["crop"] and s2 == {"mandi": ["nagaur"]}
    relab_row2 = _relabel_row_to_clarify(rec_base, d2, s2, "आज नागौर मंडी में भाव", 0.2, 0.2)
    assert relab_row2["tool_call"] == {"intent": "clarify", "missing": ["crop"], "mandi": "nagaur"}

    # Destroyed advisory issue detected independently (Codex B2 / Claude B3)
    tc_adv = {"intent": "crop_advisory", "crop": "jeera", "issue": "blight"}
    d3, s3, u3 = detect_destroyed_slots_all("जीरा में चरमा रोग लाग गयो है", "जीरा में समस्या लाग गई है", tc_adv)
    assert not u3 and d3 == ["issue"] and s3 == {"crop": ["jeera"]}
    rec_adv = {"id": "t3", "intent": "crop_advisory", "clean_text": "जीरा में चरमा रोग लाग गयो है", "tool_call": tc_adv}
    relab_row3 = _relabel_row_to_clarify(rec_adv, d3, s3, "जीरा में समस्या लाग गई है", 0.2, 0.2)
    assert relab_row3["tool_call"] == {"intent": "clarify", "missing": ["issue"], "crop": "jeera"}

    # Claude B3 counterexample: "वाली" must NOT falsely rescue destroyed "पाली"
    tc_pali = {"intent": "weather_forecast", "district": "pali", "day": "today"}
    d4, _, _ = detect_destroyed_slots_all("आज पाली में मौसम कैसा रहेगा", "आज वाली में मौसम कैसा रहेगा", tc_pali)
    assert d4 == ["district"]

    # Codex B10 & Claude N9 counterexamples:
    # 1) "चना" inside "बेचना" must NOT falsely rescue destroyed crop="chana"!
    tc_chana = {"intent": "mandi_price", "crop": "chana", "mandi": "nagaur", "day": "today"}
    d_ch, s_ch, u_ch = detect_destroyed_slots_all("आज नागौर मंडी में चना बेचना है भाव बताओ", "आज नागौर मंडी में फसल बेचना है भाव बताओ", tc_chana)
    assert not u_ch and d_ch == ["crop"] and s_ch == {"mandi": ["nagaur"]}
    # 2) "पाली" inside "दीपाली" must NOT falsely rescue destroyed district="pali"!
    d_dp, _, _ = detect_destroyed_slots_all("आज पाली में मौसम कैसा रहेगा", "आज दीपाली में मौसम कैसा रहेगा", tc_pali)
    assert d_dp == ["district"]
    # 3) "जयपुर" replacing "जोधपुर" must be flagged UNSAFE (wrong-entity hallucination!) AND
    # non-entity "खोजपुर" (sim 0.667 < 0.72) must NOT vouch for destroyed "जोधपुर"!
    tc_jod = {"intent": "weather_forecast", "district": "jodhpur", "day": "today"}
    _, _, u_jp = detect_destroyed_slots_all("आज जोधपुर में मौसम कैसा रहेगा", "आज जयपुर में मौसम कैसा रहेगा", tc_jod)
    assert u_jp is True
    d_jd, _, u_jd = detect_destroyed_slots_all("आज जोधपुर में मौसम कैसा रहेगा", "आज खोजपुर में मौसम कैसा रहेगा", tc_jod)
    assert not u_jd and d_jd == ["district"]
    # 4) Generic "रोग" must NOT falsely rescue destroyed issue="blight"!
    d_rg, s_rg, _ = detect_destroyed_slots_all("जीरा में चरमा रोग लाग गयो है", "जीरा में रोग लाग गयो है", tc_adv)
    assert d_rg == ["issue"] and s_rg == {"crop": ["jeera"]}
    # 5) Existing clarify row whose surviving companion mandi gets destroyed must be flagged as destroyed!
    tc_clr_comp = {"intent": "clarify", "missing": ["crop"], "mandi": "nagaur"}
    d_clr, _, _ = detect_destroyed_slots_all("आज नागौर मंडी में भाव बताओ", "आज मंडी में भाव बताओ", tc_clr_comp)
    assert d_clr == ["mandi"]

    # Order independence check (Codex M2): reversing input train order produces identical relabeled ID set
    src_a = tmp_path / "src_a"
    src_b = tmp_path / "src_b"
    run_synth_pipeline(
        synth_parse_args(
            [
                "--backend", "mock", "--phrasing-profile", "v2",
                "--n-train", "30", "--n-val", "12", "--n-synth-test", "12",
                "--batch-size", "32", "--max-rounds", "5", "--seed", "42",
                "--output-dir", str(src_a),
            ]
        )
    )
    src_b.mkdir(parents=True)
    for fn in ("val.jsonl", "synth_test.jsonl"):
        (src_b / fn).write_text((src_a / fn).read_text(encoding="utf-8"), encoding="utf-8")
    tr_lines = [l for l in (src_a / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    (src_b / "train.jsonl").write_text("\n".join(reversed(tr_lines)) + "\n", encoding="utf-8")

    vaani_m = RealisticVAANINoiseModel.default_fallback()
    rep_a = build_realistic_vaani_noise_dataset(src_a, tmp_path / "out_a", vaani_m, seed=42, max_train_clarify_relabel_frac=0.15)
    rep_b = build_realistic_vaani_noise_dataset(src_b, tmp_path / "out_b", vaani_m, seed=42, max_train_clarify_relabel_frac=0.15)
    assert rep_a["gold_leakage_hits"] == 0 and rep_b["gold_leakage_hits"] == 0
    assert rep_a["splits"]["val"]["relabelled_clarify_count"] == 0
    relab_ids_a = {json.loads(l)["id"] for l in (tmp_path / "out_a" / "train.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(l).get("relabelled_clarify")}
    relab_ids_b = {json.loads(l)["id"] for l in (tmp_path / "out_b" / "train.jsonl").read_text(encoding="utf-8").splitlines() if json.loads(l).get("relabelled_clarify")}
    assert relab_ids_a == relab_ids_b


# ---- 6. P2-v2 Weather Semantic Split Isolation & Gate-8 v2 Slot Probes (Codex B3, M4; Claude B2) ----


def test_p2_v2_weather_isolation_and_gate8_v2_slots(tmp_path: Path) -> None:
    # Codex B3: weather_general_districts must be strictly disjoint across train/val/synth_test!
    part = DisjointSplitPartitioner(seed=42)
    tr_g = set(part.weather_general_districts["train"])
    va_g = set(part.weather_general_districts["val"])
    te_g = set(part.weather_general_districts["synth_test"])
    assert tr_g and va_g and te_g
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)

    # Claude B2 & Codex M4: Accept + Reject Gate-8 probes for EVERY new v2 slot
    # 1) land_ha
    ok, _ = verify_query_matches_tool_call(
        "म्हारे कने 2 हेक्टेयर जमीन है, तारबंदी योजना में पात्रता बताओ?",
        "म्हारे कने 2 हेक्टेयर जमीन है तार बंदी योजना में पात्रता बताओ",
        {"intent": "govt_scheme", "scheme": "tarbandi", "query": "eligibility", "land_ha": 2},
    )
    assert ok
    ok, _ = verify_query_matches_tool_call(
        "तारबंदी योजना में पात्रता रा नियम कांई है?",
        "तार बंदी योजना में पात्रता रा नियम काई है",
        {"intent": "govt_scheme", "scheme": "tarbandi", "query": "eligibility", "land_ha": 2},
    )
    assert not ok

    # 2) hp
    ok, _ = verify_query_matches_tool_call(
        "5 एचपी सोलर पंप खातिर कुसुम योजना में सब्सिडी कितनी है?",
        "5 एचपी सोलर पंप खातिर कुसुम योजना में सब्सिडी कितनी है",
        {"intent": "govt_scheme", "scheme": "pm_kusum", "query": "subsidy", "hp": 5},
    )
    assert ok
    ok, _ = verify_query_matches_tool_call(
        "कुसुम योजना में सब्सिडी कितनी है?",
        "कुसुम योजना में सब्सिडी कितनी है",
        {"intent": "govt_scheme", "scheme": "pm_kusum", "query": "subsidy", "hp": 5},
    )
    assert not ok

    # 3) amount_lakh
    ok, _ = verify_query_matches_tool_call(
        "केसीसी में 3 लाख लोन पर ब्याज दर कितनी है?",
        "केसीसी में 3 लाख लोन पर ब्याज दर कितनी है",
        {"intent": "govt_scheme", "scheme": "kcc", "query": "interest_rate", "amount_lakh": 3},
    )
    assert ok
    ok, _ = verify_query_matches_tool_call(
        "केसीसी में ब्याज दर कितनी है?",
        "केसीसी में ब्याज दर कितनी है",
        {"intent": "govt_scheme", "scheme": "kcc", "query": "interest_rate", "amount_lakh": 3},
    )
    assert not ok

    # 4) crop_age_days
    ok, _ = verify_query_matches_tool_call(
        "म्हारी 20 दिन री जीरा री फसल में चरमा रोग लाग ग्यो है",
        "म्हारी 20 दिन री जी रा री फसल में चरमा रोग लाग ग्यो है",
        {"intent": "crop_advisory", "crop": "jeera", "issue": "blight", "crop_age_days": 20},
    )
    assert ok
    ok, _ = verify_query_matches_tool_call(
        "म्हारी जीरा री फसल में चरमा रोग लाग ग्यो है",
        "म्हारी जी रा री फसल में चरमा रोग लाग ग्यो है",
        {"intent": "crop_advisory", "crop": "jeera", "issue": "blight", "crop_age_days": 20},
    )
    assert not ok

    # 5) price_type=max/min cue & contradiction
    ok, _ = verify_query_matches_tool_call(
        "आज नागौर मंडी में जीरा रो अधिकतम भाव कतरो है?",
        "आज ना गोर मंडी में जी रा रो अधिकतम भाओ कतरो है",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today", "price_type": "max"},
    )
    assert ok
    ok, _ = verify_query_matches_tool_call(
        "आज नागौर मंडी में जीरा रो न्यूनतम भाव कतरो है?",
        "आज ना गोर मंडी में जी रा रो न्यूनतम भाओ कतरो है",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today", "price_type": "max"},
    )
    assert not ok
    ok, _ = verify_query_matches_tool_call(
        "आज नागौर मंडी में जीरा रो भाव कतरो है?",
        "आज ना गोर मंडी में जी रा रो भाओ कतरो है",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today", "price_type": "max"},
    )
    assert not ok

    # 6) period=last_week past vs future contradiction (Codex M4)
    ok, _ = verify_query_matches_tool_call(
        "पिछले हफ्ते नागौर मंडी में जीरा रो भाव कतरो रह्यो?",
        "पिछले हफ्ते ना गोर मंडी में जी रा रो भाओ कतरो रह्यो",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "period": "last_week"},
    )
    assert ok
    ok, _ = verify_query_matches_tool_call(
        "अगले सप्ताह नागौर मंडी में जीरा रो भाव कतरो रहसी?",
        "अगले सप्ताह ना गोर मंडी में जी रा रो भाओ कतरो रहसी",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "period": "last_week"},
    )
    assert not ok

    # 7) weather_forecast omitted event MUST reject spoken hazard keywords (Claude B2) + wind (Claude N1)
    ok, _ = verify_query_matches_tool_call(
        "आज नागौर जिला में मौसम कैसो रहसी?",
        "आज ना गोर जिला में मोसम कैसो रहसी",
        {"intent": "weather_forecast", "district": "nagaur", "day": "today"},
    )
    assert ok
    ok, _ = verify_query_matches_tool_call(
        "आज नागौर जिला में बारिश आवसी कांई?",
        "आज ना गोर जिला में बारीस आवसी काई",
        {"intent": "weather_forecast", "district": "nagaur", "day": "today"},
    )
    assert not ok
    ok, _ = verify_query_matches_tool_call(
        "आज नागौर जिला में तेज हवा चलसी कांई?",
        "आज ना गोर जिला में तेज हवा चलसी काई",
        {"intent": "weather_forecast", "district": "nagaur", "day": "today"},
    )
    assert not ok

    # 8) Codex M10: bound num-unit checks reject mismatched units & unbound numbers!
    for bad_clean, bad_noisy, bad_tc in (
        ("म्हारे कने 2 बीघा जमीन है, तारबंदी योजना में पात्रता बताओ?", "म्हारे कने 2 बीघा जमीन है तार बंदी योजना में पात्रता बताओ", {"intent": "govt_scheme", "scheme": "tarbandi", "query": "eligibility", "land_ha": 2}),
        ("5 सोलर पंप खातिर कुसुम योजना में सब्सिडी कितनी है?", "5 सोलर पंप खातिर कुसुम योजना में सब्सिडी कितनी है", {"intent": "govt_scheme", "scheme": "pm_kusum", "query": "subsidy", "hp": 5}),
        ("केसीसी में 3 साल के 2 लाख लोन पर ब्याज दर कितनी है?", "केसीसी में 3 साल के 2 लाख लोन पर ब्याज दर कितनी है", {"intent": "govt_scheme", "scheme": "kcc", "query": "interest_rate", "amount_lakh": 3}),
        ("20 किलो खाद जीरा में चरमा रोग के किस दिन डालूं?", "20 किलो खाद जी रा में चरमा रोग के किस दिन डालूं", {"intent": "crop_advisory", "crop": "jeera", "issue": "blight", "crop_age_days": 20}),
    ):
        ok_m10, _ = verify_query_matches_tool_call(bad_clean, bad_noisy, bad_tc)
        assert not ok_m10, f"M10 failed to reject unbound number-unit pair: {bad_clean!r} -> {bad_tc}"

    # 9) Claude N1: strict_unlabelled_cues rejects unlabelled min/max/msp/last_week on P2-v2, and rejects "पिछले हफ्ते" for day=yesterday!
    ok_n1_max, _ = verify_query_matches_tool_call(
        "आज नागौर मंडी में जीरा रो अधिकतम भाव कतरो है?",
        "आज ना गोर मंडी में जी रा रो अधिकतम भाओ कतरो है",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
        strict_unlabelled_cues=True,
    )
    assert not ok_n1_max
    ok_n1_hist, _ = verify_query_matches_tool_call(
        "आज नागौर मंडी में जीरा रो अधिकतम भाव कतरो है?",
        "आज ना गोर मंडी में जी रा रो अधिकतम भाओ कतरो है",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
        strict_unlabelled_cues=False,
    )
    assert ok_n1_hist
    ok_n1_yest, _ = verify_query_matches_tool_call(
        "पिछले हफ्ते नागौर मंडी में जीरा रो भाव कतरो रह्यो?",
        "पिछले हफ्ते ना गोर मंडी में जी रा रो भाओ कतरो रह्यो",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "yesterday"},
    )
    assert not ok_n1_yest

    # 10) Codex B10 & Claude R1: crop_advisory Gate-8 rejects noisy utterances that dropped the specific issue cue
    # AND rejects inflected stems like पकण / सूखती / मुरझावण that would crash Arm F token-level recovery!
    ok_b10_iss, _ = verify_query_matches_tool_call(
        "म्हारी जीरा री फसल में चरमा रोग लाग ग्यो है",
        "म्हारी जीरा री फसल में रोग लाग ग्यो है",
        {"intent": "crop_advisory", "crop": "jeera", "issue": "blight"},
    )
    assert not ok_b10_iss
    for bad_r1_txt, bad_r1_tc in (
        ("ग्वार री फसल पकण रो सही समय कांई है?", {"intent": "crop_advisory", "crop": "guar", "issue": "harvest_timing"}),
        ("ईसबगोल री फसल सूखती जा रही है क्या करूं?", {"intent": "crop_advisory", "crop": "isabgol", "issue": "wilt"}),
        ("चणा री फसल मुरझावण लाग गई है सलाह बताओ", {"intent": "crop_advisory", "crop": "chana", "issue": "wilt"}),
    ):
        ok_r1, _ = verify_query_matches_tool_call(bad_r1_txt, bad_r1_txt, bad_r1_tc, strict_unlabelled_cues=True)
        assert not ok_r1, f"R1 failed to reject inflected stem: {bad_r1_txt!r}"

    # 10b) Claude Minor 1: looser unlabelled min/max, काल रो with day=today, and inflected weather hazards rejected!
    for m1_txt, m1_tc in (
        ("आज नागौर मंडी में जीरा रो सबसे ज्यादा भाव कतरो है?", {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}),
        ("काल रो नागौर मंडी में जीरा रो भाव कतरो हो?", {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}),
        ("आज नागौर जिला में ठंडी हवावां चालसी कांई?", {"intent": "weather_forecast", "district": "nagaur", "day": "today"}),
        ("आज नागौर जिला में बारिशां आवसी कांई?", {"intent": "weather_forecast", "district": "nagaur", "day": "today"}),
    ):
        ok_m1, _ = verify_query_matches_tool_call(m1_txt, m1_txt, m1_tc, strict_unlabelled_cues=True)
        assert not ok_m1, f"Minor 1 failed to reject unlabelled cue: {m1_txt!r}"

    # 11) Codex M16 & Claude N2: extra_exclude_jsonl recorded & enforced in run_synth_pipeline report
    ex_p = tmp_path / "extra_dev.jsonl"
    ex_p.write_text(json.dumps({"id": "dev_001", "transcript_marwari": "एक्सक्लूडेड डेव वाक्य नागौर जीरा"}, ensure_ascii=False) + "\n", encoding="utf-8")
    v2_out = tmp_path / "v2_rep"
    rep_v2 = run_synth_pipeline(
        synth_parse_args(
            [
                "--backend", "mock", "--phrasing-profile", "v2",
                "--extra-exclude-jsonl", str(ex_p),
                "--n-train", "24", "--n-val", "12", "--n-synth-test", "12",
                "--batch-size", "32", "--max-rounds", "5", "--seed", "42",
                "--output-dir", str(v2_out),
            ]
        )
    )
    assert rep_v2["extra_exclude_sha256"] and len(rep_v2["extra_exclude_sha256"]) == 64
    assert "v2_slot_counts" in rep_v2 and "weather_event_omitted" in rep_v2["v2_slot_counts"]


# ---- 7. Qwen3-4B Per-Turn Masking, Relabeled Clean Guard & Weather Split Check (Codex M3, B3) ----


class _FakeQwen3Tokenizer:
    bos_token_id = None
    eos_token_id = 151645
    pad_token_id = 151643

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        last_asst = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
        parts: List[str] = []
        for idx, m in enumerate(messages):
            role, content = m["role"], m["content"]
            if role == "assistant" and idx == last_asst and (not add_generation_prompt):
                parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [ord(ch) for ch in text]


def test_qwen3_masking_relabeled_clean_guard_and_weather_disjoint() -> None:
    tok = _FakeQwen3Tokenizer()
    pol = resolve_chat_template_policy(tok)
    assert pol.non_final_assistant_differs is True

    tc = {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}
    tr = execute_tool_call(tc)
    rec = {
        "id": "q3_001",
        "split": "train",
        "intent": "mandi_price",
        "clean_text": "आज नागौर मंडी में जीरा रो भाव कांई है?",
        "noisy_asr": "आज ना गोर मंडी में जी रा रो भाओ काई है",
        "tool_call": tc,
        "tool_call_text": f"<tool_call>{json.dumps(tc, separators=(',', ':'))}</tool_call>",
        "tool_result_text": format_tool_result(tr),
        "reply_text": "<reply>आज नागौर मंडी में जीरा रो भाव 24500 रुपया प्रति क्विंटल है।</reply>",
        "system_prompt": TWO_STEP_SYSTEM_PROMPT,
    }
    msgs = build_two_step_messages(rec, input_field="noisy_asr")
    exs = build_sft_examples_for_dialogue(tok, msgs, max_seq_len=4096, policy=pol)
    assert exs is not None and len(exs) == 2
    for ex in exs:
        assert all(lab == -100 for lab in ex["labels"][: ex["prompt_len"]])
        assert all(lab != -100 for lab in ex["labels"][ex["prompt_len"] :])

    # Codex M3: clean_text MUST be rejected on relabelled_clarify / arm_view_only='noisy_asr' rows!
    relab_rec = {
        "id": "relab_001",
        "split": "train",
        "intent": "clarify",
        "clean_text": "आज नागौर मंडी में जीरा रो भाव कांई है?",
        "noisy_asr": "आज मंडी में भाव काई है",
        "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]},
        "tool_call_text": '<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>',
        "tool_result_text": None,
        "reply_text": "<reply>कृपया फसल अर मंडी रो नाम बताओ सा।</reply>",
        "relabelled_clarify": True,
        "arm_view_only": "noisy_asr",
    }
    with pytest.raises(ValueError, match="clean_text"):
        FarmerSFTDataset([relab_rec], tok, input_field="clean_text", max_seq_len=4096)
    with pytest.raises(ValueError, match="clean_text"):
        _validate_split_records([relab_rec], expected_split="train", mode="lora_bf16", input_field="clean_text")
    # Allowed cleanly on noisy_asr!
    ds_ok = FarmerSFTDataset([relab_rec], tok, input_field="noisy_asr", max_seq_len=4096, require_paired_fit=True)
    assert len(ds_ok) == 1

    # Codex B3: semantic weather collision across train/val rejected even with different scenario_groups!
    w_tr = [{"id": "w1", "intent": "weather_forecast", "scenario_group": "weather_nagaur_rain", "clean_text": "नागौर मौसम आज", "noisy_asr": "ना गोर मोसम आज", "tool_call": {"intent": "weather_forecast", "district": "nagaur", "day": "today"}}]
    w_va = [{"id": "w2", "intent": "weather_forecast", "scenario_group": "weather_nagaur_fog", "clean_text": "नागौर रो मौसम बताओ", "noisy_asr": "ना गोर रो मोसम बताओ", "tool_call": {"intent": "weather_forecast", "district": "nagaur", "day": "today"}}]
    with pytest.raises(ValueError, match="semantic weather"):
        _assert_train_val_disjoint(w_tr, w_va)

    # Real cached Qwen/Qwen3-4B tokenizer two-turn BPE boundary verification (Codex Qwen assessment!)
    try:
        from transformers import AutoTokenizer

        real_qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    except Exception:
        real_qwen_tok = None
    if real_qwen_tok is not None:
        real_pol = resolve_chat_template_policy(real_qwen_tok)
        assert real_pol.non_final_assistant_differs is True
        assert _resolve_stop_ids(real_qwen_tok) == [151645]
        real_exs = build_sft_examples_for_dialogue(real_qwen_tok, msgs, max_seq_len=1280, policy=real_pol)
        assert real_exs is not None and len(real_exs) == 2
        assert all(ex["content_utf8_bytes"] > 0 and ex["supervised_tokens"] > 0 for ex in real_exs)

    # Conditional vision_tower exclusion
    class _TextOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8)

    class _Multimodal(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8)
            self.vision_tower = nn.Linear(8, 8)

    assert getattr(build_gemma_lora_config(16, 32, model=_TextOnly()), "exclude_modules", None) is None
    assert getattr(build_gemma_lora_config(16, 32, model=_Multimodal()), "exclude_modules", None) == ".*vision_tower.*"


# ---- 8. Dev-60 Builder & Two-Way Recorder Guard (Codex m2, Claude Minor) ----


def test_dev60_builder_and_two_way_repo_guard(tmp_path: Path) -> None:
    p2_dir = tmp_path / "p2"
    run_synth_pipeline(
        synth_parse_args(
            [
                "--backend", "mock",
                "--n-train", "30", "--n-val", "100", "--n-synth-test", "12",
                "--batch-size", "64", "--max-rounds", "5", "--seed", "42",
                "--output-dir", str(p2_dir),
            ]
        )
    )
    # Codex m2: missing train_jsonl MUST fail closed
    with pytest.raises((FileNotFoundError, ValueError)):
        build_dev60_prompts_from_val(
            val_jsonl=p2_dir / "val.jsonl",
            train_jsonl=tmp_path / "does_not_exist.jsonl",
            out_dir=tmp_path / "bad_dev60",
            seed=42,
        )

    dev_dir = tmp_path / "dev60"
    meta = build_dev60_prompts_from_val(
        val_jsonl=p2_dir / "val.jsonl",
        train_jsonl=p2_dir / "train.jsonl",
        out_dir=dev_dir,
        seed=42,
    )
    assert meta["count"] == 60 and meta["gold_leakage_hits"] == 0 and meta["train_overlap_hits"] == 0

    dev_jsonl = dev_dir / "marwari_dev_60_prompts.jsonl"
    # Direction 1: Dev-60 -> Gold repo blocked
    with pytest.raises(ValueError, match="Refusing to bind non-Gold prompts"):
        create_app(jsonl_path=dev_jsonl, repo=DEFAULT_REPO)
    # Direction 2: Gold-prefixed prompts -> Dev-60 repo blocked (Claude Minor) + MIXED Gold+Dev blocked (Codex M17!)
    first_dev = json.loads(dev_jsonl.read_text(encoding="utf-8").splitlines()[0])
    fake_gold = tmp_path / "fake_gold.jsonl"
    fake_gold.write_text(json.dumps({**first_dev, "id": "gold_001"}, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to bind Gold-100 prompts"):
        create_app(jsonl_path=fake_gold, repo="Ved-iitm/marwari-farmer-voice-dev-60")

    mixed_gold_dev = tmp_path / "mixed_gold_dev.jsonl"
    mixed_gold_dev.write_text(
        json.dumps(first_dev, ensure_ascii=False) + "\n"
        + json.dumps({**first_dev, "id": "gold_099"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Refusing to bind Gold-100 prompts"):
        create_app(jsonl_path=mixed_gold_dev, repo="Ved-iitm/marwari-farmer-voice-dev-60")

    app = create_app(jsonl_path=dev_jsonl, repo="Ved-iitm/marwari-farmer-voice-dev-60")
    assert app.state.store.get_summary()["total"] == 60


# ---- 9. Whisper 5-Best Oracle, Winning-Call Agreement & Turn-1 Wrong Action (Codex B5, M6, M7; Claude Majors 16-18) ----


def test_nbest_oracle_empty_rank0_winning_entity_and_turn1_wrong_action() -> None:
    assert TURN1_MAX_NEW_TOKENS == 256 and TURN2_MAX_NEW_TOKENS == 256
    w = softmax_beam_weights([-0.2, -0.5, -1.0])
    assert sum(w) == pytest.approx(1.0, abs=1e-6) and w[0] > w[1] > w[2]

    # Codex M7: missing beam scores MUST fail closed for beam_softmax
    with pytest.raises(ValueError):
        aggregate_nbest_turn1_votes(
            ['<tool_call>{"intent":"clarify","missing":["crop"]}</tool_call>'] * 2,
            beam_scores=[None, None],
            weighting="beam_softmax",
        )

    # Codex entity_agreement mismatch counterexample: 2 jeera calls vs 3 wheat calls with different days
    t1_votes = [
        '<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>',
        '<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>',
        '<tool_call>{"intent":"mandi_price","crop":"wheat","mandi":"nagaur","day":"today"}</tool_call>',
        '<tool_call>{"intent":"mandi_price","crop":"wheat","mandi":"nagaur","day":"yesterday"}</tool_call>',
        '<tool_call>{"intent":"mandi_price","crop":"wheat","mandi":"nagaur","period":"last_week"}</tool_call>',
    ]
    vote = aggregate_nbest_turn1_votes(t1_votes, weighting="uniform")
    assert vote["consensus_tc"]["crop"] == "jeera"
    assert vote["call_agreement"] == pytest.approx(0.40, abs=1e-4)
    assert vote["entity_agreement"] == pytest.approx(0.40, abs=1e-4)  # NOT 0.60 from wheat!

    # Codex M7: empty rank-0 followed by valid rank-1 MUST score 0.0 on 1-best (never promote rank-1!)
    rec_ok = {
        "id": "d1",
        "intent": "mandi_price",
        "clean_text": "आज नागौर मंडी में जीरा रो भाव",
        "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
    }
    oracle_empty = evaluate_nbest_oracle_entity_recovery(
        [rec_ok],
        [[{"rank": 0, "text": "", "score": -0.1}, {"rank": 1, "text": "आज नागौर मंडी में जीरा रो भाव", "score": -0.2}]],
        expected_k=2,
    )
    assert oracle_empty["empty_rank0_count"] == 1
    assert oracle_empty["exact_1best_entity_recall"] == 0.0
    assert oracle_empty["exact_kbest_oracle_entity_recall"] == 1.0

    # Codex M6 & Claude Majors 16/17: Turn-1 wrong_action ignores Turn-2 bad reply; invalid calls get 0% coverage;
    # frozen_threshold suppresses Gold risk-coverage curve!
    rec_clarify = {
        "id": "d2",
        "intent": "clarify",
        "clean_text": "आज भाव बताओ",
        "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]},
    }
    hyps = [
        [{"rank": 0, "text": "आज नागौर मंडी में जीरा रो भाव", "score": -0.1}] * 2,
        [{"rank": 0, "text": "अस्पष्ट आवाज", "score": -0.5}, {"rank": 1, "text": "अस्पष्ट आवाज दो", "score": -0.6}],
    ]

    # Case A: Correct Turn-1 action on d1 + hallucinated Turn-2 reply -> wrong_action MUST be False!
    def _bad_t2_gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
        outs = []
        for msgs in batch_msgs:
            if len(msgs) > 2:
                outs.append("<reply>आज भाव 999999 रुपया है।</reply>")  # hallucinated Turn 2!
            elif "जीरा" in msgs[-1]["content"]:
                outs.append('<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>')
            elif "दो" in msgs[-1]["content"]:
                outs.append('<tool_call>{"intent":"mandi_price","crop":"wheat","mandi":"kota","day":"today"}</tool_call>')
            else:
                outs.append('<tool_call>{"intent":"mandi_price","crop":"sarson","mandi":"pali","day":"today"}</tool_call>')
        return outs

    sum_frozen, traces = evaluate_nbest_slm_and_abstention(
        [rec_ok, rec_clarify], hyps, _bad_t2_gen, weighting="uniform", frozen_threshold=0.60, expected_k=2
    )
    assert sum_frozen["risk_coverage_curve"] is None  # Codex B5: Gold curve suppressed!
    assert sum_frozen["threshold_mode"] == "frozen_single_point"
    assert traces[0]["consensus_turn1_action_correct"] is True
    assert traces[0]["consensus_wrong_action"] is False  # Turn-2 hallucination != wrong Turn-1 action!
    assert traces[1]["consensus_wrong_action"] is True   # Action on clarify clip IS wrong action!
    op = sum_frozen["selected_operating_point"]
    assert op["valid_response_coverage"] == 0.5
    assert op["wrong_action_rate_all"] == 0.0            # d2 abstained at 0.50 < 0.60!
    assert op["non_action_false_action_rate"] == 0.0
    assert op["end_to_end_task_success_with_abstention"] == 0.5  # Actual scored clarify earns credit on d2!

    # Case B: All-invalid outputs at theta=0.0 MUST get 0.0 valid_response_coverage (Codex M6!)
    def _invalid_gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
        return ["NOT_A_TOOL_CALL" for _ in batch_msgs]

    sum_inv, _ = evaluate_nbest_slm_and_abstention(
        [rec_ok], [hyps[0]], _invalid_gen, weighting="uniform", frozen_threshold=0.0, expected_k=2
    )
    assert sum_inv["selected_operating_point"]["valid_response_coverage"] == 0.0

    # Case C (Codex M13): Empty Turn-2 after a wrong Turn-1 action MUST yield 0.0 valid_response_coverage
    # WHILE still counting the executed wrong Turn-1 action in wrong_action_rate_all!
    def _empty_t2_wrong_t1(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
        outs = []
        for msgs in batch_msgs:
            if len(msgs) > 2:
                outs.append("")  # empty Turn-2 reply!
            else:
                outs.append('<tool_call>{"intent":"mandi_price","crop":"wheat","mandi":"kota","day":"today"}</tool_call>')
        return outs

    sum_m13, _ = evaluate_nbest_slm_and_abstention(
        [rec_ok], [hyps[0]], _empty_t2_wrong_t1, weighting="uniform", frozen_threshold=0.0, expected_k=2
    )
    assert sum_m13["selected_operating_point"]["valid_response_coverage"] == 0.0
    assert sum_m13["selected_operating_point"]["wrong_action_rate_all"] == 1.0


# ---- 10. Repaired 72B Schema Sync, Constrained JSON & Fail-Closed Guards (Codex M5; Claude Majors 11-14) ----


def test_repaired_72b_schema_json_constraints_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Claude Major 14, N3 & Codex M11: ALL 15 ADVISORY_TABLE issues + full weather events + today_evening + optional mandi MSP!
    for _crop, issue in ADVISORY_TABLE.keys():
        assert issue in FEWSHOT_SCHEMA_ADDENDUM, f"Missing advisory issue {issue!r} in FEWSHOT_SCHEMA_ADDENDUM"
    assert "premium_commercial" in FEWSHOT_SCHEMA_ADDENDUM
    assert '"event":"rain|frost|heatwave|hail|dust_storm|fog|wind|alert|mavath_rain"' in FEWSHOT_SCHEMA_ADDENDUM
    assert "today_evening" in FEWSHOT_SCHEMA_ADDENDUM
    for bogus in ("weed_control", "pest_control", "seed_treatment", "storage"):
        assert bogus not in FEWSHOT_SCHEMA_ADDENDUM

    branches = FEWSHOT_TURN1_JSON_SCHEMA["anyOf"]
    assert len(branches) == 9
    # Branch 1a requires mandi for standard mandi_price; Branch 1b allows omitting mandi ONLY when price_type=="msp"
    mandi_std = branches[0]["properties"]["tool_call"]
    assert "mandi" in mandi_std["required"]
    mandi_msp = branches[1]["properties"]["tool_call"]
    assert "mandi" not in mandi_msp["required"] and mandi_msp["properties"]["price_type"] == {"const": "msp"}
    weather_branch = branches[2]["properties"]["tool_call"]
    assert "today_evening" in weather_branch["properties"]["day"]["enum"]
    for ev_k in ("wind", "alert", "mavath_rain"):
        assert ev_k in weather_branch["properties"]["event"]["enum"]
    # Clarify branches forbid putting 'scheme' in both missing and top-level keys!
    clarify_branches = [b["properties"]["tool_call"] for b in branches if b["properties"]["tool_call"]["properties"]["intent"] == {"const": "clarify"}]
    assert len(clarify_branches) == 3
    for cb in clarify_branches:
        assert "scheme" not in cb["properties"]
    assert FEWSHOT_TURN2_JSON_SCHEMA["required"] == ["reply"]

    # Deterministic JSON -> XML formatting for all 3 envelope shapes
    t1_act = format_structured_72b_output(
        '{"tool_call":{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}}', is_turn2=False
    )
    assert t1_act == '<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>'
    t1_clr = format_structured_72b_output(
        '{"tool_call":{"intent":"clarify","missing":["crop"]},"reply":"कृपया फसल बताओ सा।"}', is_turn2=False
    )
    assert t1_clr == '<tool_call>{"intent":"clarify","missing":["crop"]}</tool_call>\n<reply>कृपया फसल बताओ सा।</reply>'
    t2_rep = format_structured_72b_output('{"reply":"आज भाव 24500 रुपया है सा।"}', is_turn2=True)
    assert t2_rep == "<reply>आज भाव 24500 रुपया है सा।</reply>"
    assert strip_qwen_chat_framing(t1_act + "<|im_end|>") == t1_act

    # Codex M5 / Claude Major 11: backend without `json_schema` MUST fail closed (never silently drop constraints!)
    def _no_schema_backend(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
        return ["" for _ in batch_msgs]

    with pytest.raises(RuntimeError, match="json_schema"):
        make_repaired_72b_fewshot_generator(_no_schema_backend, use_structured_json=True)

    # VLLM72BBackend._build_structured_sampling_params MUST fail closed if vllm constraint classes fail!
    dummy_backend = object.__new__(VLLM72BBackend)
    dummy_backend._SamplingParams = lambda **kw: kw
    import builtins

    real_import = builtins.__import__

    def _block_vllm(name: str, *args: Any, **kwargs: Any):
        if name.startswith("vllm"):
            raise ImportError("simulated missing vllm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_vllm)
    with pytest.raises(RuntimeError, match="Fail-closed"):
        dummy_backend._build_structured_sampling_params(256, json_schema=FEWSHOT_TURN1_JSON_SCHEMA)
    monkeypatch.undo()

    # Validate all 6 locked intents & receipt writing
    six_recs = [
        {"id": "s1", "intent": "mandi_price", "clean_text": "नागौर जीरा भाव", "noisy_asr": "ना गोर जी रा भाव", "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}},
        {"id": "s2", "intent": "weather_forecast", "clean_text": "नागौर आज मौसम", "noisy_asr": "ना गोर आज मोसम", "tool_call": {"intent": "weather_forecast", "district": "nagaur", "day": "today"}},
        {"id": "s3", "intent": "govt_scheme", "clean_text": "पीएम किसान किस्त", "noisy_asr": "पी एम किसान किश्त", "tool_call": {"intent": "govt_scheme", "scheme": "pm_kisan", "query": "installment_amount"}},
        {"id": "s4", "intent": "crop_advisory", "clean_text": "जीरा चरमा रोग", "noisy_asr": "जी रा चरमा रोग", "tool_call": {"intent": "crop_advisory", "crop": "jeera", "issue": "blight"}},
        {"id": "s5", "intent": "clarify", "clean_text": "आज भाव बताओ", "noisy_asr": "आज भाओ बताओ", "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]}},
        {"id": "s6", "intent": "out_of_scope", "clean_text": "क्रिकेट मैच", "noisy_asr": "क्रिकेट मेच", "tool_call": {"intent": "out_of_scope", "reason": "sports"}},
    ]

    def _good_json_72b(batch_msgs: Any, max_new_tokens: int = 256, json_schema: Any = None) -> List[str]:
        assert json_schema is not None
        outs = []
        for msgs in batch_msgs:
            u = msgs[-1]["content"]
            if u.startswith("<tool_result>"):
                outs.append(json.dumps({"reply": "आज भाव 24500 रुपया अर जानकारी उपलब्ध है सा।"}, ensure_ascii=False))
            elif "जीरा" in u or "जी रा" in u:
                if "चरमा" in u:
                    outs.append(json.dumps({"tool_call": {"intent": "crop_advisory", "crop": "jeera", "issue": "blight"}}))
                else:
                    outs.append(json.dumps({"tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}}))
            elif "मौसम" in u or "मोसम" in u:
                outs.append(json.dumps({"tool_call": {"intent": "weather_forecast", "district": "nagaur", "day": "today"}}))
            elif "किसान" in u:
                outs.append(json.dumps({"tool_call": {"intent": "govt_scheme", "scheme": "pm_kisan", "query": "installment_amount"}}))
            elif "क्रिकेट" in u:
                outs.append(json.dumps({"tool_call": {"intent": "out_of_scope", "reason": "sports"}, "reply": "माफ करजो सा, केवल खेती जानकारी दे सकूं हूं।"}, ensure_ascii=False))
            else:
                outs.append(json.dumps({"tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]}, "reply": "कृपया फसल अर मंडी रो नाम बताओ सा।"}, ensure_ascii=False))
        return outs

    rep = validate_72b_ref_on_synth(
        six_recs, _good_json_72b, tmp_path / "ok_72b", model_revision="495f39366efef23836d0cfae4fbe635880d2be31"
    )
    assert rep["protocol_gate_passed"] is True
    receipt_p = tmp_path / "ok_72b" / "qwen72b_synth_validation_receipt.json"
    assert receipt_p.exists()
    # Codex B9: 6-row toy receipt MUST be rejected by Gold-100 full-500 min_records=500 gate!
    with pytest.raises((ValueError, RuntimeError), match="n_records"):
        validate_72b_synth_receipt(receipt_p, min_records=500)
    # Passes only when explicitly requesting min_records=6
    assert validate_72b_synth_receipt(receipt_p, min_records=6)["n_records"] == 6

    # Missing an intent must fail closed
    with pytest.raises(ValueError, match="missing locked intents"):
        validate_72b_ref_on_synth(six_recs[:2], _good_json_72b, tmp_path / "inc_72b")


# ---- 11. run_r2_eval Scorer Hashes, Strict Manifest, Receipts, Resume & Stats (Codex B5-B11, M8-M15; Claude B4, N5-N7) ----


def test_r2_eval_scorer_hashes_manifest_receipts_and_stats(tmp_path: Path) -> None:
    hashes = verify_frozen_scorer_hashes()
    assert len(hashes) == 4 and "src/slm/eval_sft.py" in hashes

    sha40 = "a" * 40
    # Missing seed rejected (Claude B4)
    with pytest.raises(ValueError, match="explicit integer 'seed'"):
        validate_arm_manifest([{"name": "a1", "group": "gemma_v1_clean", "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV}])
    # Duplicate (group, seed) rejected (Codex B6)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_arm_manifest([
            {"name": "a1", "group": "gemma_v1_clean", "seed": 42, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV},
            {"name": "a2", "group": "gemma_v1_clean", "seed": 42, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV},
        ])
    # Unpinned HF revision rejected (Claude B4 / Codex M9)
    with pytest.raises(ValueError, match="40-char hex"):
        validate_arm_manifest([{"name": "a1", "group": "gemma_v1_clean", "seed": 42, "base_model": PINNED_GEMMA_BASE}])
    # Incomplete Gold manifest rejected (Codex B6)
    with pytest.raises(ValueError, match="Strict Gold-100 manifest mismatch"):
        validate_arm_manifest(
            [{"name": "a1", "group": "gemma_v1_clean", "seed": 42, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/a1", "adapter_revision": sha40}],
            strict_gold_manifest=True,
        )

    # Complete 19-arm strict Gold manifest with exact pinned Gemma/Qwen3 bases + unique adapters passes!
    full_19 = []
    for idx, (g, s) in enumerate(sorted(EXPECTED_R2_GOLD_ARMS)):
        is_qwen = g.startswith("qwen3_")
        full_19.append(
            {
                "name": f"{g}_s{s}",
                "group": g,
                "seed": s,
                "base_model": PINNED_QWEN3_BASE if is_qwen else PINNED_GEMMA_BASE,
                "base_revision": PINNED_QWEN3_REV if is_qwen else PINNED_GEMMA_REV,
                "adapter": f"Ved-iitm/{g}-s{s}",
                "adapter_revision": f"{idx:040x}",
            }
        )
    assert len(validate_arm_manifest(full_19, strict_gold_manifest=True)) == 19

    # Codex B8 & Claude N5: strict Gold manifest MUST reject wrong base family, adapterless arm, & duplicate adapter binding!
    wrong_family = json.loads(json.dumps(full_19))
    for sp in wrong_family:
        if sp["group"].startswith("qwen3_"):
            sp["base_model"] = PINNED_GEMMA_BASE
            sp["base_revision"] = PINNED_GEMMA_REV
            break
    with pytest.raises(ValueError, match="Qwen3 arm"):
        validate_arm_manifest(wrong_family, strict_gold_manifest=True)

    no_adapter = json.loads(json.dumps(full_19))
    no_adapter[0]["adapter"] = None
    no_adapter[0]["adapter_revision"] = None
    with pytest.raises(ValueError, match="mandatory LoRA"):
        validate_arm_manifest(no_adapter, strict_gold_manifest=True)

    dup_adapter = json.loads(json.dumps(full_19))
    dup_adapter[1]["adapter"] = dup_adapter[0]["adapter"]
    dup_adapter[1]["adapter_revision"] = dup_adapter[0]["adapter_revision"]
    with pytest.raises(ValueError, match="duplicate \\(adapter, adapter_revision\\)"):
        validate_arm_manifest(dup_adapter, strict_gold_manifest=True)

    # Codex B5: Gold-100 with N-best enabled MUST reject missing Dev receipt BEFORE loading any model!
    dummy_items = [
        {"id": "g1", "intent": "clarify", "clean_text": "भाव बताओ", "p1_asr": "भाओ बताओ", "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]}}
    ]
    with pytest.raises(ValueError, match="dev-abstention-receipt-json"):
        run_round2_evaluation(
            arm_specs=full_19,
            items=dummy_items,
            waveforms=None,
            whisper_p1_path=None,
            out_dir=tmp_path / "gold_blocked",
            eval_split="gold100",
            run_nbest=True,
            nbest_arm_name="gemma_v2_realistic_s42",
            dev_abstention_receipt_path=None,
        )

    # Claude Major 19: N-best enabled without nbest_arm_name MUST fail closed!
    with pytest.raises(ValueError, match="nbest-arm-name"):
        run_round2_evaluation(
            arm_specs=[full_19[0]],
            items=dummy_items,
            waveforms=None,
            whisper_p1_path=None,
            out_dir=tmp_path / "dev_blocked",
            eval_split="dev60",
            run_nbest=True,
            nbest_arm_name=None,
        )

    # Valid Dev receipt passes validation; forged/unknown/mismatched receipts fail closed (Codex B9)!
    v2_real_spec = next(sp for sp in full_19 if sp["name"] == "gemma_v2_realistic_s42")
    rec_p = tmp_path / "dev_receipt.json"
    rec_payload = {
        "schema_version": "r2_dev_abstention_receipt_v1",
        "dev_split": "dev60",
        "dev_source_sha256": "b" * 64,
        "nbest_arm_name": v2_real_spec["name"],
        "nbest_arm_adapter": v2_real_spec["adapter"],
        "nbest_arm_adapter_revision": v2_real_spec["adapter_revision"],
        "weighting": "uniform",
        "theta": 0.6,
        "scorer_hashes": hashes,
    }
    rec_p.write_text(json.dumps(rec_payload), encoding="utf-8")
    assert validate_dev_abstention_receipt(rec_p, full_19, hashes)["theta"] == 0.6

    # Claude N10: selector-produced nonzero theta (0.75 from DEFAULT_ABSTENTION_THRESHOLDS on 5 items
    # keeping >=80% valid_response_coverage while cutting wrong_action_rate_all 0.20 -> 0.00)
    # MUST pass validate_dev_abstention_receipt end-to-end!
    recs_n10 = [
        {
            "id": f"d{i}",
            "intent": "mandi_price",
            "clean_text": "आज नागौर मंडी में जीरा रो भाव",
            "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
        }
        for i in range(1, 5)
    ] + [
        {
            "id": "d5",
            "intent": "clarify",
            "clean_text": "आज भाव बताओ",
            "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]},
        }
    ]
    hyps_n10 = [
        [{"rank": r, "text": "आज नागौर मंडी में जीरा रो भाव", "score": -0.1 * (r + 1)} for r in range(5)]
        for _ in range(4)
    ] + [
        [
            {"rank": 0, "text": "अस्पष्ट 0", "score": -0.5},
            {"rank": 1, "text": "अस्पष्ट 1", "score": -0.6},
            {"rank": 2, "text": "अस्पष्ट 2", "score": -0.7},
            {"rank": 3, "text": "अस्पष्ट 3", "score": -0.8},
            {"rank": 4, "text": "अस्पष्ट 4", "score": -0.9},
        ]
    ]

    def _n10_sel_gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
        outs = []
        for msgs in batch_msgs:
            if len(msgs) > 2:
                outs.append("<reply>आज नागौर मंडी में जीरा रो भाव 24500 रुपया प्रति क्विंटल है सा।</reply>")
            elif "जीरा" in msgs[-1]["content"]:
                outs.append('<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>')
            elif "0" in msgs[-1]["content"] or "1" in msgs[-1]["content"]:
                outs.append('<tool_call>{"intent":"mandi_price","crop":"wheat","mandi":"kota","day":"today"}</tool_call>')
            else:
                outs.append('<tool_call>{"intent":"mandi_price","crop":"sarson","mandi":"pali","day":"today"}</tool_call>')
        return outs

    dev_sel_nb, _ = evaluate_nbest_slm_and_abstention(
        recs_n10, hyps_n10, _n10_sel_gen, weighting="uniform", frozen_threshold=None, expected_k=5
    )
    chosen_theta = float(dev_sel_nb["selected_operating_point"]["threshold"])
    assert chosen_theta == 0.75  # 3/5=0.60 agreement abstained at 0.75 while 4/5=80% coverage held!
    sel_rec_p = tmp_path / "selector_dev_receipt.json"
    sel_rec_p.write_text(json.dumps({**rec_payload, "theta": chosen_theta}), encoding="utf-8")
    assert validate_dev_abstention_receipt(sel_rec_p, full_19, hashes)["theta"] == 0.75

    for bad_label, mut in (
        ("uniform", {"weighting": "beam_softmax"}),
        ("dev_source_sha256", {"dev_source_sha256": "unknown"}),
        ("adapter", {"nbest_arm_adapter": None}),
        ("theta_off_grid", {"theta": 0.37}),
        ("scorer hash", {"scorer_hashes": {k: v for k, v in hashes.items() if k != "src/slm/eval_sft.py"}}),
    ):
        bp = tmp_path / f"bad_rec_{bad_label.replace(' ', '_')}.json"
        bp.write_text(json.dumps({**rec_payload, **mut}), encoding="utf-8")
        with pytest.raises(ValueError):
            validate_dev_abstention_receipt(bp, full_19, hashes)

    # Claude R2: verify_strict_gold_adapter_provenance blocks swapped learned/random adapters!
    v2_rev = "1" * 40
    v2_tr_sha = "2" * 64
    v2_va_sha = "3" * 64
    r1_rev_map = {k: v[0] for k, v in PINNED_R1_METRICS_SHA256.items()}
    prov_19 = []
    fake_metrics_by_binding: Dict[Any, bytes] = {}
    import hashlib as _hl

    for idx, (g, s) in enumerate(sorted(EXPECTED_R2_GOLD_ARMS)):
        is_q = g.startswith("qwen3_")
        ad_rev = r1_rev_map.get((g, s), f"{idx + 10:040x}")
        spec_p = {
            "name": f"{g}_s{s}",
            "group": g,
            "seed": s,
            "base_model": PINNED_QWEN3_BASE if is_q else PINNED_GEMMA_BASE,
            "base_revision": PINNED_QWEN3_REV if is_q else PINNED_GEMMA_REV,
            "adapter": f"Ved-iitm/{g}-s{s}",
            "adapter_revision": ad_rev,
        }
        prov_19.append(spec_p)
        fld = "clean_text" if "clean" in g else "noisy_asr"
        if g in ("gemma_v1_clean", "gemma_v1_learned", "qwen3_v1_clean", "qwen3_v1_learned"):
            ds_r, tr_s, va_s = PINNED_P2_V1_REV, PINNED_R1_TRAIN_TARGETS_SHA256, PINNED_R1_VAL_TARGETS_SHA256
        elif g == "gemma_v1_random":
            ds_r, tr_s, va_s = f"{PINNED_P2_V1_REV}_arm_c", PINNED_R1_TRAIN_TARGETS_SHA256, PINNED_R1_VAL_TARGETS_SHA256
        elif g == "gemma_v1_realistic":
            ds_r, tr_s, va_s = f"{PINNED_P2_V1_REV}_arm_d", "4" * 64, PINNED_R1_VAL_TARGETS_SHA256
        elif g in ("gemma_v2_clean", "gemma_v2_mild"):
            ds_r, tr_s, va_s = v2_rev, v2_tr_sha, v2_va_sha
        else:
            ds_r, tr_s, va_s = f"{v2_rev}_arm_f", "5" * 64, v2_va_sha
        met_obj = {
            "model_id": spec_p["base_model"],
            "model_revision": spec_p["base_revision"],
            "seed": s,
            "input_field": fld,
            "dataset_revision": ds_r,
            "global_opt_steps": 1587 if is_q else 846,
            "selected_checkpoint_opt_step": 1587 if is_q else 846,
            "checkpoint_select": "final",
            "dropped_train_count": 0,
            "dropped_val_count": 0,
            "train_targets_sha256": tr_s,
            "val_targets_sha256": va_s,
        }
        fake_metrics_by_binding[(spec_p["adapter"], ad_rev)] = json.dumps(met_obj).encode("utf-8")

    # Skip the 2 historical Round-1 SHA checks by testing all 17 Round-2 arms (including reversed v2 order!)
    r2_only_specs = list(reversed([sp for sp in prov_19 if (sp["group"], sp["seed"]) not in PINNED_R1_METRICS_SHA256]))
    assert len(verify_strict_gold_adapter_provenance(r2_only_specs, metrics_fetcher=lambda a, r: fake_metrics_by_binding[(a, r)])) == 17

    # Swapping learned_s43 and random_s43 adapters MUST fail closed (Claude R2)!
    swapped = json.loads(json.dumps(r2_only_specs))
    i_lrn = next(i for i, sp in enumerate(swapped) if sp["name"] == "gemma_v1_learned_s43")
    i_rnd = next(i for i, sp in enumerate(swapped) if sp["name"] == "gemma_v1_random_s43")
    swapped[i_lrn]["adapter"], swapped[i_rnd]["adapter"] = swapped[i_rnd]["adapter"], swapped[i_lrn]["adapter"]
    swapped[i_lrn]["adapter_revision"], swapped[i_rnd]["adapter_revision"] = swapped[i_rnd]["adapter_revision"], swapped[i_lrn]["adapter_revision"]
    with pytest.raises(ValueError, match="Adapter provenance failure"):
        verify_strict_gold_adapter_provenance(swapped, metrics_fetcher=lambda a, r: fake_metrics_by_binding[(a, r)])

    # Codex B11: --resume cache MUST invalidate if p1_asr inputs change!
    fp_orig = _compute_eval_input_fingerprint(dummy_items, hashes)
    fp_mut = _compute_eval_input_fingerprint([{**dummy_items[0], "p1_asr": "बदला हुआ इनपुट"}], hashes)
    assert fp_orig != fp_mut
    res_dir = tmp_path / "resume_chk"
    res_dir.mkdir()
    arm0 = full_19[0]
    (res_dir / f"arm_meta_{arm0['name']}.json").write_text(
        json.dumps({**arm0, "eval_input_fingerprint": fp_orig, "clean": {}, "p1_asr": {}}), encoding="utf-8"
    )
    (res_dir / f"clean_predictions_{arm0['name']}.jsonl").write_text(json.dumps({"id": "g1"}) + "\n", encoding="utf-8")
    (res_dir / f"p1_predictions_{arm0['name']}.jsonl").write_text(json.dumps({"id": "g1"}) + "\n", encoding="utf-8")
    assert _try_load_resumed_arm(res_dir, arm0, ["g1"], fp_orig) is not None
    assert _try_load_resumed_arm(res_dir, arm0, ["g1"], fp_mut) is None

    # Claude Major 20 & N7: synth_val fallback loads cleanly + emits dev_selection_receipt.json + merge_e4_72b uses it!
    sv_p = tmp_path / "val.jsonl"
    sv_p.write_text(
        json.dumps({"id": "v1", "intent": "clarify", "clean_text": "भाव बताओ", "noisy_asr": "भाओ बताओ", "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]}}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    sv_items, sv_meta = load_synth_val_dataset(sv_p)
    assert len(sv_items) == 1 and sv_meta["source"] == "synth_val"

    def _stub_factory(base_model_dir: str, adapter_dir: Any, **_kw: Any):
        def _gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
            if adapter_dir and "learned" in str(adapter_dir):
                return ['<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कृपया फसल अर मंडी बताओ सा।</reply>' for _ in batch_msgs]
            return ['<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ करजो सा।</reply>' for _ in batch_msgs]
        return _gen, (lambda: None)

    two_arms = [
        next(sp for sp in full_19 if sp["name"] == "gemma_v1_clean_s42"),
        next(sp for sp in full_19 if sp["name"] == "gemma_v1_learned_s42"),
    ]
    sv_out = tmp_path / "sv_eval"
    sv_sum = run_round2_evaluation(
        arm_specs=two_arms,
        items=sv_items,
        waveforms=None,
        whisper_p1_path=None,
        out_dir=sv_out,
        eval_split="synth_val",
        split_meta=sv_meta,
        run_nbest=False,
        slm_factory=_stub_factory,
    )
    dev_sel_p = sv_out / "dev_selection_receipt.json"
    assert dev_sel_p.exists()
    dev_sel = validate_dev_selection_receipt(dev_sel_p, two_arms, hashes)
    assert dev_sel["best_4b_arm_name"] == "gemma_v1_learned_s42"
    assert len(dev_sel["candidate_arms"]) == 2
    assert sv_sum["dev_selection_receipt"]["best_4b_arm_name"] == "gemma_v1_learned_s42"

    # Claude R3: partial Dev selection receipt (missing Qwen3 / other arms!) MUST fail against full 19-arm manifest!
    with pytest.raises(ValueError, match="candidate_arms does not match full"):
        validate_dev_selection_receipt(dev_sel_p, full_19, hashes, require_complete_arm_set=True)
    # Tampered best_4b_arm_name disagreeing with argmax(candidate_arms) MUST fail!
    tampered_sel = tmp_path / "tampered_sel.json"
    tampered_sel.write_text(json.dumps({**dev_sel, "best_4b_arm_name": "gemma_v1_clean_s42"}), encoding="utf-8")
    with pytest.raises(ValueError, match="argmax"):
        validate_dev_selection_receipt(tampered_sel, two_arms, hashes)

    # Codex B6, M8 & Claude N6: 3-seed overlap + clean_view + centered 3-seed bootstrap p-value!
    def _mk_traces(flags: List[bool]) -> List[Dict[str, Any]]:
        return [
            {"id": f"g_{i:03d}", "breakdown_core": {"task_success": bool(ok), "slot_f1": 1.0 if ok else 0.2}}
            for i, ok in enumerate(flags)
        ]

    a_asr = {s: _mk_traces([True] * 4 + [False] * 6) for s in (42, 43, 44)}
    b_asr_partial = {42: _mk_traces([True] * 6 + [False] * 4)}
    with pytest.raises(ValueError, match="Missing required seeds"):
        compute_multiseed_arm_comparison(a_asr, b_asr_partial, expected_seeds=(42, 43, 44))

    b_asr = {s: _mk_traces([True] * 6 + [False] * 4) for s in (42, 43, 44)}
    a_cln = {s: _mk_traces([True] * 7 + [False] * 3) for s in (42, 43, 44)}
    b_cln = {s: _mk_traces([True] * 9 + [False] * 1) for s in (42, 43, 44)}
    comp = compute_multiseed_arm_comparison(
        a_asr, b_asr, clean_traces_by_seed_a=a_cln, clean_traces_by_seed_b=b_cln, expected_seeds=(42, 43, 44)
    )
    assert comp["n_items"] == 10
    bp_val = comp["seed_averaged_item_bootstrap_task_core"]["bootstrap_p_value"]
    assert 0.0 <= bp_val <= 1.0
    assert comp["clean_view"]["seed_mean_delta"] == pytest.approx(0.20, abs=1e-4)
    assert comp["seed_averaged_clean_vs_asr_did_task_core"]["did"] == pytest.approx(0.0, abs=1e-4)

    # Codex M15 & Claude N7: merge_e4_72b_into_r2_summary enforces dev_selection_receipt + 72B full-500 receipt!
    bad_72b_rec = tmp_path / "bad_72b_no_schema.json"
    bad_72b_rec.write_text(json.dumps({"protocol_gate_passed": True, "n_records": 500}), encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError), match="schema_version"):
        validate_72b_synth_receipt(bad_72b_rec, min_records=500)

    fake_72b_rec = tmp_path / "fake_72b_500.json"
    fake_72b_rec.write_text(
        json.dumps(
            {
                "schema_version": "r2_qwen72b_synth_receipt_v1",
                "model_id": "Qwen/Qwen2.5-72B-Instruct",
                "model_revision": "495f39366efef23836d0cfae4fbe635880d2be31",
                "use_structured_json": True,
                "turn1_max_new_tokens": 256,
                "turn2_max_new_tokens": 256,
                "n_records": 500,
                "protocol_gate_passed": True,
                "clean_protocol_complete_rate": 0.99,
                "noisy_protocol_complete_rate": 0.99,
                "clean_protocol_by_intent": {k: 0.99 for k in ("mandi_price", "weather_forecast", "govt_scheme", "crop_advisory", "clarify", "out_of_scope")},
                "noisy_protocol_by_intent": {k: 0.99 for k in ("mandi_price", "weather_forecast", "govt_scheme", "crop_advisory", "clarify", "out_of_scope")},
            }
        ),
        encoding="utf-8",
    )
    q72b_dir = tmp_path / "q72b_gold"
    q72b_dir.mkdir()
    (q72b_dir / "gold_p1_predictions_qwen72b_repaired.jsonl").write_text(
        (sv_out / "p1_predictions_gemma_v1_learned_s42.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (q72b_dir / "gold_clean_predictions_qwen72b_repaired.jsonl").write_text(
        (sv_out / "clean_predictions_gemma_v1_learned_s42.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )
    merged = merge_e4_72b_into_r2_summary(
        r2_eval_dir=sv_out,
        qwen72b_dir=q72b_dir,
        qwen72b_synth_receipt_path=fake_72b_rec,
        dev_selection_receipt_path=dev_sel_p,
        out_path=q72b_dir / "round2_final_combined_summary.json",
    )
    assert merged["e4_72b_vs_dev_selected_4b"]["compared_against_4b"] == "gemma_v1_learned_s42"
    assert merged["e4_72b_vs_dev_selected_4b"]["comparator_selection_source"] == "dev_selection_receipt"
    assert "qwen72b_repaired_vs_gemma_v1_learned_s42" in merged["secondary_holm_bonferroni"]["adjusted_pvalues"]


def test_whisper_nbest_init_ids_and_collapse_guard() -> None:
    from types import SimpleNamespace
    from src.evals.nbest_abstention import (
        _resolve_whisper_decoder_init_ids,
        _validate_nbest_not_collapsed,
    )

    fake_proc = SimpleNamespace(
        get_decoder_prompt_ids=lambda language, task, no_timestamps: [(3, 50364), (1, 50276), (2, 50360)]
    )
    fake_model = SimpleNamespace(generation_config=SimpleNamespace(decoder_start_token_id=50258), config=None)
    assert _resolve_whisper_decoder_init_ids(fake_proc, fake_model) == [50258, 50276, 50360, 50364]

    # Collapsed 5-best across >=10 clips MUST fail closed (even with distinct scores or partial collapse)!
    collapsed_diff_scores = [
        [{"rank": i, "text": f"same_{c}", "score": -0.15 - 1e-4 * i, "score_source": "sequences_scores"} for i in range(5)]
        for c in range(10)
    ]
    with pytest.raises(RuntimeError, match="collapsed to duplicate beams"):
        _validate_nbest_not_collapsed(collapsed_diff_scores, num_beams=5)

    partial_collapse = [
        [{"rank": i, "text": f"same_{c}", "score": -0.15, "score_source": "sequences_scores"} for i in range(5)]
        for c in range(9)
    ] + [[{"rank": i, "text": f"div_{i}", "score": -0.15 - 0.01 * i, "score_source": "sequences_scores"} for i in range(5)]]
    with pytest.raises(RuntimeError, match="collapsed to duplicate beams"):
        _validate_nbest_not_collapsed(partial_collapse, num_beams=5)

    # Diverse 5-best passes cleanly
    diverse = [
        [{"rank": i, "text": f"hyp_{c}_{i}", "score": -0.15 - 0.01 * i, "score_source": "sequences_scores"} for i in range(5)]
        for c in range(10)
    ]
    _validate_nbest_not_collapsed(diverse, num_beams=5)

