"""Offline unit tests for Phase P2 synthetic farmer dataset generation, provenance, isolation, and grounding."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from src.data.synth_farmer import (
    DEFAULT_GOLD_JSONL,
    DISJOINT_GROUP_INTENTS,
    DisjointSplitPartitioner,
    GoldLeakageGuard,
    RealASRErrorModel,
    ScenarioBlueprint,
    _allocate_counts,
    generate_scenario_blueprints_for_deficits,
    parse_args,
    parse_teacher_json,
    run_synth_pipeline,
    validate_and_finalize_record,
    verify_query_matches_tool_call,
)
from src.evals.tools_mock import execute_tool_call
from src.slm.sft_gemma import FarmerSFTDataset, resolve_sft_records
from tests.test_sft_gemma import _DummyChatTokenizer


def test_real_asr_error_model_rejects_official_test_rows(tmp_path: Path):
    bad_jsonl = tmp_path / "official_test_asr_errors.jsonl"
    bad_jsonl.write_text(
        json.dumps(
            {
                "language": "Marwari",
                "clean_ref": "अथे एक पेड़ है",
                "whisper_hyp": "अठे एक पेड़ है",
                "partition": "official_test",
                "allow_p2_noise": False,
                "subs": 1,
                "dels": 0,
                "ins": 0,
                "ref_words": 4,
                "cer": 0.1,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-validation"):
        RealASRErrorModel.from_jsonl(bad_jsonl)


def test_real_asr_error_model_learns_confusions_from_validation_rows(tmp_path: Path):
    val_jsonl = tmp_path / "heldout_val_asr_errors.jsonl"
    rows = [
        {
            "language": "Marwari",
            "clean_ref": "सब्जी तोल रयो है अथे केमिस्ट",
            "whisper_hyp": "सब्जी दोल रियो है अठे खेमिस्ट",
            "partition": "validation",
            "allow_p2_noise": True,
            "subs": 3,
            "dels": 0,
            "ins": 0,
            "ref_words": 6,
            "cer": 0.15,
        }
        for _ in range(3)
    ]
    val_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    model = RealASRErrorModel.from_jsonl(val_jsonl)
    assert model.stats["source_rows_used"] == 3
    assert model.stats["exemplars_available"] == 3
    assert "source_sha256" in model.stats
    assert "त" in model.char_confusions or "थ" in model.char_confusions
    for src_ch, pairs in model.char_confusions.items():
        if 0x0915 <= ord(src_ch) <= 0x0939:
            for dst_ch, _ in pairs:
                assert not (0x093E <= ord(dst_ch) <= 0x094C)


def test_gold_leakage_guard_catches_duplicates_compound_splits_and_avoids_false_positives(tmp_path: Path):
    # Duplicate Gold prompts MUST be rejected by constructor
    with pytest.raises(ValueError, match="Duplicate Gold prompt"):
        GoldLeakageGuard(["आज नागौर मंडी में जीरा रो भाव बताओ", "आज नागौर मंडी में जीरा रो भाव बताओ?"])

    guard = GoldLeakageGuard.from_jsonl(DEFAULT_GOLD_JSONL)
    assert len(guard.norm_prompts) == 100

    # Exact Gold #1 prompt MUST be rejected
    bad_exact, _ = guard.check("आज नागौर मंडी में जीरा रो भाव कांई चाल रह्यो है?")
    assert bad_exact is True

    # Near-duplicate (missing one word) MUST also be rejected
    bad_near, _ = guard.check("नागौर मंडी में जीरा रो भाव कांई चाल रह्यो है")
    assert bad_near is True

    # Codex M1: Compound-split paraphrase MUST be caught via space-stripped char 4-gram Jaccard
    bad_split, reason_split = guard.check("आज ना गोर मंडी में जी रा रो भाओ काई चाल रह्यो है")
    assert bad_split is True and reason_split is not None

    # Claude M2: Natural phrasing with DIFFERENT crop AND mandi MUST NOT be falsely rejected
    ok_diff_ent, reason_diff = guard.check("आज पाली मंडी में चना रो भाव कांई चाल रह्यो है")
    assert ok_diff_ent is False and reason_diff is None

    # Distinct training query using a different mandi/crop MUST pass
    ok_fresh, reason = guard.check("डीडवाना अनाज मंडी में मेथी रो आज रो अधिकतम भाव कतरो चाल रह्यो है?")
    assert ok_fresh is False and reason is None


def test_disjoint_split_partitioner_persists_across_multiple_rounds_and_all_splits():
    part = DisjointSplitPartitioner(seed=42)
    deficits = {
        "val": _allocate_counts(100),
        "synth_test": _allocate_counts(100),
        "train": _allocate_counts(400),
    }
    bps_r1, next_seq = generate_scenario_blueprints_for_deficits(
        deficits, part, seed=101, round_idx=1, seq_start=1, min_open_bucket=1
    )
    # Round 2 refill ONLY for train (simulating val & synth_test already full -> old B1 bug!)
    bps_r2, _ = generate_scenario_blueprints_for_deficits(
        {"train": _allocate_counts(200), "val": {}, "synth_test": {}},
        part,
        seed=202,
        round_idx=2,
        seq_start=next_seq,
        min_open_bucket=1,
    )
    all_bps = bps_r1 + bps_r2

    # Globally unique scenario IDs across rounds
    all_ids = [bp.scenario_id for bp in all_bps]
    assert len(set(all_ids)) == len(all_ids)

    groups_by_split = {
        sp: {bp.scenario_group for bp in all_bps if bp.split == sp and bp.intent in DISJOINT_GROUP_INTENTS}
        for sp in ("train", "val", "synth_test")
    }
    assert groups_by_split["train"].isdisjoint(groups_by_split["val"])
    assert groups_by_split["train"].isdisjoint(groups_by_split["synth_test"])
    assert groups_by_split["val"].isdisjoint(groups_by_split["synth_test"])

    # Codex B2 / Claude M7: Atomic (crop, mandi) pairs MUST be disjoint even across compare_mandi & multi_crop!
    from src.evals.tools_mock import BASE_CROP_PRICES, MANDI_OFFSETS

    atomic_by_split = {sp: set() for sp in ("train", "val", "synth_test")}
    for bp in all_bps:
        if bp.intent == "mandi_price":
            cs = [c.strip() for c in str(bp.tool_call.get("crop", "")).split(",") if c.strip()]
            ms = [m.strip() for m in str(bp.tool_call.get("mandi", "")).split(",") if m.strip()]
            for c in cs:
                for m in ms:
                    if c in BASE_CROP_PRICES and m in MANDI_OFFSETS:
                        atomic_by_split[bp.split].add((c, m))
    assert atomic_by_split["train"].isdisjoint(atomic_by_split["val"])
    assert atomic_by_split["train"].isdisjoint(atomic_by_split["synth_test"])
    assert atomic_by_split["val"].isdisjoint(atomic_by_split["synth_test"])

    # _allocate_counts(1) must pick mandi_price (highest weight), not out_of_scope
    alloc_one = _allocate_counts(1)
    assert sum(alloc_one.values()) == 1 and alloc_one["mandi_price"] == 1


def test_gate8_query_slot_alignment_and_validate_record_adversarial():
    guard = GoldLeakageGuard.from_jsonl(DEFAULT_GOLD_JSONL)
    asr = RealASRErrorModel.default_fallback()
    call = {"intent": "mandi_price", "crop": "methi", "mandi": "didwana", "day": "today"}
    res = execute_tool_call(call)
    bp = ScenarioBlueprint(
        scenario_id="p2_test_1",
        split="train",
        scenario_group="mandi_pair_methi_didwana",
        intent="mandi_price",
        difficulty="clean_core",
        tool_call=call,
        tool_result=res,
        prompt_hint="test",
    )

    # Codex B5 / Claude B4: Question asks for Jodhpur wheat when blueprint is Didwana methi -> MUST REJECT
    rec_wrong_q, st_wrong_q = validate_and_finalize_record(
        bp,
        {
            "clean_text": "जोधपुर मंडी में आज गेहूं रो भाव कतरो चाल रह्यो है?",
            "noisy_asr": "जोदपुर मंडी में आज गेहू रो भाओ कतरो चाल रह्यो है",
            "reply_text": f"डीडवाना मंडी में आज मेथी रो औसत भाव {res['quotes'][0]['modal_price']} रुपया क्विंटल है।",
        },
        gold_guard=guard,
        asr_model=asr,
        rng=random.Random(1),
    )
    assert rec_wrong_q is None and st_wrong_q.startswith("query_slot_mismatch:")

    # Clarify asking with missing=["crop"] MUST REJECT a question that actually names a crop
    ok_clar, err_clar = verify_query_matches_tool_call(
        "पाली मंडी में जीरा रो भाव बताओ",
        "पाली मंडी में जी रा रो भाओ बताओ",
        {"intent": "clarify", "mandi": "pali", "missing": ["crop"]},
    )
    assert not ok_clar and "missing_crop" in (err_clar or "")

    # Noisy entity corruption turning one known crop into another known crop MUST fail recoverability
    ok_mut, err_mut = verify_query_matches_tool_call(
        "डीडवाना मंडी में मेथी रो भाव बताओ",
        "डीडवाना मंडी में मोठ रो भाओ बताओ",
        call,
    )
    assert not ok_mut and "noisy_mutated_to_wrong_crop" in (err_mut or "")

    # Hallucinated price 99999 MUST be rejected
    rec_bad, status_bad = validate_and_finalize_record(
        bp,
        {
            "clean_text": "डीडवाना अनाज मंडी में मेथी रो आज रो ताजा भाव बताओ",
            "noisy_asr": "डिडवाना अनाज मंडी में मेती रो आज रो ताजा भाओ बताओ",
            "reply_text": "डीडवाना मंडी में आज मेथी 99999 रुपया क्विंटल बिक रही है।",
        },
        gold_guard=guard,
        asr_model=asr,
        rng=random.Random(1),
    )
    assert rec_bad is None and "99999" in status_bad

    # Spelled-out number bypass MUST be rejected
    rec_spelled, status_spelled = validate_and_finalize_record(
        bp,
        {
            "clean_text": "डीडवाना अनाज मंडी में मेथी रो आज रो ताजा भाव बताओ",
            "noisy_asr": "डिडवाना अनाज मंडी में मेती रो आज रो ताजा भाओ बताओ",
            "reply_text": "डीडवाना मंडी में आज मेथी बत्तीस हजार रुपया क्विंटल बिक रही है।",
        },
        gold_guard=guard,
        asr_model=asr,
        rng=random.Random(1),
    )
    assert rec_spelled is None and status_spelled.startswith("ungrounded:")

    # Markdown bullets & closing XML tags & 40-word replies MUST be rejected
    rec_md, status_md = validate_and_finalize_record(
        bp,
        {
            "clean_text": "डीडवाना अनाज मंडी में मेथी रो आज रो ताजा भाव बताओ",
            "noisy_asr": "डिडवाना अनाज मंडी में मेती रो आज रो ताजा भाओ बताओ",
            "reply_text": f"- डीडवाना में **मेथी** {res['quotes'][0]['modal_price']} रुपया है।",
        },
        gold_guard=guard,
        asr_model=asr,
        rng=random.Random(1),
    )
    assert rec_md is None and status_md == "reply_has_markdown_or_newline"

    rec_tag, status_tag = validate_and_finalize_record(
        bp,
        {
            "clean_text": "डीडवाना अनाज मंडी में मेथी रो आज रो ताजा भाव बताओ",
            "noisy_asr": "डिडवाना अनाज मंडी में मेती रो आज रो ताजा भाओ बताओ",
            "reply_text": f"डीडवाना मंडी में मेथी {res['quotes'][0]['modal_price']} रुपया है।</reply><end_of_turn>",
        },
        gold_guard=guard,
        asr_model=asr,
        rng=random.Random(1),
    )
    assert rec_tag is None and status_tag == "contains_forbidden_xml_or_control_tags"

    # Grounded concise reply MUST pass (space-only compound split counts as non-zero CER!)
    rec_ok, status_ok = validate_and_finalize_record(
        bp,
        {
            "clean_text": "डीडवाना अनाज मंडी में मेथी रो आज रो ताजा भाव बताओ",
            "noisy_asr": "डीडवाना अनाज मंडी में मे थी रो आज रो ताजा भाव बताओ",
            "reply_text": f"डीडवाना मंडी में आज मेथी रो औसत भाव {res['quotes'][0]['modal_price']} रुपया क्विंटल है।",
        },
        gold_guard=guard,
        asr_model=asr,
        rng=random.Random(1),
    )
    assert rec_ok is not None and status_ok == "ok"
    assert rec_ok["noise_source"] == "teacher_conditioned_p1_exemplars"
    assert rec_ok["noisy_vs_clean_cer"] > 0.0
    assert rec_ok["tool_result_text"].startswith("<tool_result>")
    assert rec_ok["reply_text"].startswith("<reply>")


def test_parse_teacher_json_strict_types_and_strips_fences():
    raw = '```json\n{"clean_text": "a b c d", "noisy_asr": "a b e d", "reply_text": "<reply>ok reply text here</reply>"}\n```'
    assert parse_teacher_json(raw) == {
        "clean_text": "a b c d",
        "noisy_asr": "a b e d",
        "reply_text": "ok reply text here",
    }
    # JSON null for clean_text or reply_text MUST return None (never stringify "None")
    assert parse_teacher_json('{"clean_text": null, "noisy_asr": "x", "reply_text": "y"}') is None
    assert parse_teacher_json('{"clean_text": "x", "noisy_asr": 123, "reply_text": "y"}') is None


def test_pipeline_rejects_max_rounds_zero_and_fails_closed_on_incomplete(tmp_path: Path, monkeypatch):
    args_zero = parse_args(["--backend", "mock", "--max-rounds", "0", "--output-dir", str(tmp_path / "z")])
    with pytest.raises(ValueError, match="max-rounds"):
        run_synth_pipeline(args_zero)

    # Simulate a teacher that always returns invalid JSON -> MUST raise RuntimeError,
    # save incomplete_report.json, and NEVER call push_dataset_artifacts_to_hub!
    from src.data import synth_farmer as sf

    pushed = []
    monkeypatch.setattr(sf, "verify_dataset_hub_write_access", lambda *a, **kw: None)
    monkeypatch.setattr(sf, "push_dataset_artifacts_to_hub", lambda *a, **kw: pushed.append(True))

    class _BadBackend:
        def __init__(self, *a, **kw):
            pass

        def generate_batch(self, bps, prompts):
            return [("not valid json", "stop") for _ in bps]

    monkeypatch.setattr(sf, "MockTeacherBackend", _BadBackend)
    out_bad = tmp_path / "incomplete"
    args_inc = parse_args(
        [
            "--backend",
            "mock",
            "--n-train",
            "6",
            "--n-val",
            "6",
            "--n-synth-test",
            "6",
            "--max-rounds",
            "2",
            "--output-dir",
            str(out_bad),
            "--push-to-hub",
        ]
    )
    with pytest.raises(RuntimeError, match="Phase P2 incomplete"):
        run_synth_pipeline(args_inc)
    assert (out_bad / "incomplete_report.json").exists()
    assert pushed == []


def test_vllm_backend_prompt_encoding_blocks_double_bos_missing_template_and_overflow():
    from src.data.synth_farmer import VLLMTeacherBackend

    # Create bare instance without loading vLLM GPU engine to unit-test encoding & safety invariants
    class _FakeTok:
        bos_token_id = 2
        chat_template = "ok"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return "<bos><start_of_turn>user\n" + msgs[0]["content"] + "<end_of_turn>\n<start_of_turn>model\n"

        def encode(self, text, add_special_tokens=True):
            assert add_special_tokens is False
            parts = text.split("<bos>")
            toks = []
            for idx, part in enumerate(parts):
                if idx > 0:
                    toks.append(2)
                toks.extend([10] * min(len(part), 50))
            return toks

    b = object.__new__(VLLMTeacherBackend)
    b.tokenizer = _FakeTok()
    b.max_model_len = 80
    b.max_tokens = 20
    b.template_renderer = b._resolve_template_renderer("fake/model")

    ids = b._encode_prompt("hello")
    assert ids.count(2) == 1

    # Overflow check: prompt + max_tokens > max_model_len MUST raise ValueError
    b.max_model_len = 25
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        b._encode_prompt("hello " * 30)

    # Double BOS check MUST raise RuntimeError
    b.max_model_len = 500
    with pytest.raises(RuntimeError, match="Double BOS"):
        b._encode_prompt("extra <bos> inside")

    # Missing chat template MUST fail closed (never send raw unformatted prompt)
    class _BrokenTok:
        chat_template = None

        def apply_chat_template(self, *a, **kw):
            raise ValueError("no chat template")

    b.tokenizer = _BrokenTok()
    with pytest.raises(RuntimeError, match="Fail-closed"):
        b._resolve_template_renderer("nonexistent/no-template")


def test_pipeline_resume_recovers_from_partial_checkpoint(tmp_path: Path):
    out_dir = tmp_path / "p2_resume"
    args1 = parse_args(
        [
            "--backend", "mock",
            "--n-train", "12", "--n-val", "6", "--n-synth-test", "6",
            "--batch-size", "16", "--max-rounds", "3", "--seed", "11",
            "--output-dir", str(out_dir),
        ]
    )
    rep1 = run_synth_pipeline(args1)
    assert rep1["counts"] == {"train": 12, "val": 6, "synth_test": 6}

    # Truncate train.jsonl to 6 rows (keeping first rows and forcing new intents on resume -> old B1 dup-ID bug!)
    tr_lines = (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
    (out_dir / "train.jsonl").write_text("\n".join(tr_lines[:6]) + "\n", encoding="utf-8")

    args2 = parse_args(
        [
            "--backend", "mock",
            "--n-train", "12", "--n-val", "6", "--n-synth-test", "6",
            "--batch-size", "16", "--max-rounds", "3", "--seed", "11",
            "--output-dir", str(out_dir),
            "--resume",
        ]
    )
    rep2 = run_synth_pipeline(args2)
    assert rep2["complete"] is True
    assert rep2["counts"] == {"train": 12, "val": 6, "synth_test": 6}
    assert 0.0 < rep2["acceptance_rate"] <= 1.0
    # Resumed train.jsonl + val.jsonl MUST have unique IDs and pass production resolve_sft_records!
    tr2, va2 = resolve_sft_records(
        mode="lora_bf16",
        train_jsonl=str(out_dir / "train.jsonl"),
        val_jsonl=str(out_dir / "val.jsonl"),
    )
    assert len({r["id"] for r in tr2 + va2}) == len(tr2) + len(va2)

    # Codex M1: Resuming with incompatible config (different seed) MUST be refused!
    args_bad_resume = parse_args(
        [
            "--backend", "mock",
            "--n-train", "12", "--n-val", "6", "--n-synth-test", "6",
            "--seed", "999", "--output-dir", str(out_dir), "--resume",
        ]
    )
    with pytest.raises(RuntimeError, match="incompatible --resume"):
        run_synth_pipeline(args_bad_resume)


def test_gate8_reaudit_counterexamples_noisy_recoverability_and_false_matches():
    # Codex B3 / Claude M2: Quantity mutation 10->18 and deleted crop MUST fail Gate 8
    ok_q, err_q = verify_query_matches_tool_call(
        "म्हारे कने 10 क्विंटल जीरा है नागौर मंडी रो आज रो भाव बताओ",
        "म्हारे कने 18 क्विंटल जीरा है नागौर मंडी रो आज रो भाओ बताओ",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today", "quantity_qtl": 10},
    )
    assert not ok_q and "noisy_number_mismatch" in (err_q or "")

    ok_del, err_del = verify_query_matches_tool_call(
        "नागौर मंडी में जीरा रो आज भाव कतरो है",
        "नागौर मंडी में रो आज भाओ कतरो है",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
    )
    assert not ok_del and "noisy_missing_entity:crop:jeera" in (err_del or "")

    # Claude M4 / Codex M4: Substring / competing entity traps MUST NOT false-accept!
    assert not verify_query_matches_tool_call(
        "नागौर अनाज मंडी रो भाव बताओ",
        "नागोर अनाज मंडी रो भाओ बताओ",
        {"intent": "mandi_price", "crop": "pomegranate", "mandi": "nagaur", "day": "today"},
    )[0]
    assert not verify_query_matches_tool_call(
        "बीकानेर मंडी में मूंगफली रो भाव बताओ",
        "बिकानेर मंडी में मूंगफली रो भाओ बताओ",
        {"intent": "mandi_price", "crop": "moong", "mandi": "bikaner", "day": "today"},
    )[0]
    assert not verify_query_matches_tool_call(
        "बाड़मेर में आज मौसम बताओ",
        "बाडमेर में आज मोसम बताओ",
        {"intent": "govt_scheme", "scheme": "tarbandi", "query": "subsidy"},
    )[0]
    assert not verify_query_matches_tool_call(
        "पशु बीमा योजना री सब्सिडी बताओ",
        "पशु बिमा योजना री सब्सिडी बताओ",
        {"intent": "govt_scheme", "scheme": "pmfby", "query": "subsidy"},
    )[0]
    assert not verify_query_matches_tool_call(
        "गोपाल क्रेडिट कार्ड रो ब्याज बताओ",
        "गोपाल क्रेडिट कार्ड रो ब्याज बताओ",
        {"intent": "govt_scheme", "scheme": "kcc", "query": "interest_rate"},
    )[0]
    assert not verify_query_matches_tool_call(
        "जोधपुर में अगले 13 दिन बारिश आवसी कांई?",
        "जोदपुर में अगले 13 दिन बारीस आवसी काई",
        {"intent": "weather_forecast", "district": "jodhpur", "days": 3, "event": "rain"},
    )[0]
    # Weather event & day mismatch rejected (Claude M3 / Codex M3)
    assert not verify_query_matches_tool_call(
        "जोधपुर में आज बारिश आवसी कांई?",
        "जोदपुर में आज बारीस आवसी काई",
        {"intent": "weather_forecast", "district": "jodhpur", "day": "tomorrow", "event": "hail"},
    )[0]
    # Natural inflections & spoken quantity & "जीरै -> जीरे" MUST pass cleanly!
    assert verify_query_matches_tool_call(
        "नागौर मंडी में दस क्विंटल चने रो आज रो भाव बताओ",
        "नागोर मंडी में दस क्विंटल चने रो आज रो भाओ बताओ",
        {"intent": "mandi_price", "crop": "chana", "mandi": "nagaur", "day": "today", "quantity_qtl": 10},
    )[0]
    assert verify_query_matches_tool_call(
        "नागौर मंडी में जीरै रो आज रो भाव बताओ",
        "नागोर मंडी में जीरे रो आज रो भाओ बताओ",
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
    )[0]


def test_end_to_end_mock_synth_pipeline_feeds_sft_gemma_cleanly(tmp_path: Path):
    out_dir = tmp_path / "p2_mock"
    args = parse_args(
        [
            "--backend",
            "mock",
            "--n-train",
            "48",
            "--n-val",
            "12",
            "--n-synth-test",
            "12",
            "--batch-size",
            "32",
            "--max-rounds",
            "4",
            "--seed",
            "7",
            "--output-dir",
            str(out_dir),
        ]
    )
    report = run_synth_pipeline(args)
    assert report["complete"] is True
    assert report["counts"] == {"train": 48, "val": 12, "synth_test": 12}
    assert report["shortfalls"] == {}
    assert report["acceptance_rate"] > 0.5
    assert (out_dir / "artifact_manifest.json").exists()
    assert set(report["by_intent"]["train"].keys()) == {
        "mandi_price",
        "weather_forecast",
        "govt_scheme",
        "crop_advisory",
        "clarify",
        "out_of_scope",
    }

    # Verify generated train.jsonl + val.jsonl pass strict production resolve_sft_records + FarmerSFTDataset!
    tr_recs, va_recs = resolve_sft_records(
        mode="lora_bf16",
        train_jsonl=str(out_dir / "train.jsonl"),
        val_jsonl=str(out_dir / "val.jsonl"),
    )
    assert len(tr_recs) == 48 and len(va_recs) == 12

    tok = _DummyChatTokenizer()
    ds_clean = FarmerSFTDataset(tr_recs[:10], tokenizer=tok, input_field="clean_text", max_seq_len=2048)
    ds_noisy = FarmerSFTDataset(tr_recs[:10], tokenizer=tok, input_field="noisy_asr", max_seq_len=2048)
    assert len(ds_clean) == 10 and len(ds_noisy) == 10
    assert any(ex["assistant_turns"] == 2 for ex in ds_noisy.examples)
    assert any(ex["assistant_turns"] == 1 for ex in ds_noisy.examples)


def test_foreign_script_guard_catches_bengali_leakage(tmp_path: Path):
    from src.data.synth_farmer import _has_foreign_script

    assert _has_foreign_script("पीएम कुসুম सोलर पम्प योजना") is True
    assert _has_foreign_script("पीएम कुसुम सोलर पम्प योजना rate 40% ₹2000") is False

    gold = GoldLeakageGuard(["एकदम अलग वाक्य है जो मेल नहीं खाएगा"])
    val_jsonl = tmp_path / "val_err.jsonl"
    val_jsonl.write_text(
        json.dumps(
            {
                "language": "Marwari",
                "clean_ref": "सोलर पंप योजना किसान हिस्सा",
                "whisper_hyp": "सोलर पम्प योजन किसान हिसा",
                "partition": "validation",
                "allow_p2_noise": True,
                "subs": 2,
                "dels": 0,
                "ins": 0,
                "ref_words": 5,
                "cer": 0.12,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    asr_model = RealASRErrorModel.from_jsonl(val_jsonl)
    bp = ScenarioBlueprint(
        scenario_id="p2_test_bengali",
        split="train",
        scenario_group="scheme_pm_kusum_farmer_share",
        intent="govt_scheme",
        difficulty="clean_core",
        tool_call={"intent": "govt_scheme", "scheme": "pm_kusum", "query": "farmer_share"},
        tool_result={"status": "ok", "intent": "govt_scheme", "scheme": "pm_kusum", "farmer_share_pct": 40, "subsidy_pct": 60},
        prompt_hint="farmer_share",
    )
    # Foreign script in noisy_asr MUST force clean Devanagari hybrid_p1_fallback instead of leaking Bengali
    rec, reason = validate_and_finalize_record(
        bp,
        {
            "clean_text": "पीएम कुसुम सोलर पंप योजना में किसान को कितना हिस्सा देना पड़ेगा जी",
            "noisy_asr": "पीएम कुসুম सोलर पम्प योजना मे किसान को कितना हिस्सा देना पडेगा जी",
            "reply_text": "पीएम कुसुम योजना में किसान को 40% हिस्सा देना होगा और सरकार 60% सब्सिडी देगी।",
        },
        gold_guard=gold,
        asr_model=asr_model,
        rng=random.Random(42),
    )
    assert rec is not None and reason == "ok"
    assert rec["noise_source"] == "hybrid_p1_fallback"
    assert not _has_foreign_script(rec["noisy_asr"])

    # Foreign script in clean_text MUST be hard rejected
    rec_bad, reason_bad = validate_and_finalize_record(
        bp,
        {
            "clean_text": "पीएम कुসুম सोलर पंप योजना में किसान को कितना हिस्सा देना पड़ेगा जी",
            "noisy_asr": "पीएम कुसुम सोलर पम्प योजना मे किसान को कितना हिस्सा देना पडेगा जी",
            "reply_text": "पीएम कुसुम योजना में किसान को 40% हिस्सा देना होगा और सरकार 60% सब्सिडी देगी।",
        },
        gold_guard=gold,
        asr_model=asr_model,
        rng=random.Random(42),
    )
    assert rec_bad is None and reason_bad == "foreign_script_in_clean"
