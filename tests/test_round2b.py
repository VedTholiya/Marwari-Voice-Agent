"""Offline regression tests for Round-2b post-hoc exploratory replication (Arm D-random + 3-seed eval)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.data.round2_noise import (
    RealisticVAANINoiseModel,
    _check_day_companion,
    apply_matched_random_realistic_destroyed,
    build_matched_random_realistic_dataset,
    build_realistic_vaani_noise_dataset,
    detect_destroyed_slots_all,
)
from src.evals.run_r2_eval import (
    PINNED_GEMMA_BASE,
    PINNED_GEMMA_REV,
    PINNED_P2_V1_REV,
    PINNED_R1_VAL_TARGETS_SHA256,
    _compute_eval_input_fingerprint,
    verify_frozen_scorer_hashes,
)
from src.evals.run_r2b_posthoc import (
    PINNED_ARM_D_TRAIN_TARGETS_SHA256,
    PINNED_ARM_F_TRAIN_TARGETS_SHA256,
    PINNED_P2_V2_REV,
    PINNED_P2_V2_VAL_TARGETS_SHA256,
    PINNED_R2B_DATASET_FILE_SHA256,
    REQUIRED_BASELINE_ARMS,
    _git_blob_sha1,
    run_dev60_environment_parity_probe,
    run_r2b_posthoc_eval,
    validate_r2b_manifest,
    verify_baseline_trace_blob_sha1,
    verify_r2b_adapter_provenance,
)
from src.evals.tools_mock import execute_tool_call, format_tool_result
from src.slm.sft_gemma import TWO_STEP_SYSTEM_PROMPT


def _make_sample_p2_dir(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    mandis = ["nagaur", "jodhpur", "bikaner", "kota", "jaipur", "ajmer", "sikar", "alwar"]
    crops = ["jeera", "wheat", "bajra", "chana", "guar", "sarson", "moong", "isabgol"]
    m_hi = {"nagaur": "नागौर", "jodhpur": "जोधपुर", "bikaner": "बीकानेर", "kota": "कोटा", "jaipur": "जयपुर", "ajmer": "अजमेर", "sikar": "सीकर", "alwar": "अलवर"}
    c_hi = {"jeera": "जीरा", "wheat": "गेहूं", "bajra": "बाजरा", "chana": "चना", "guar": "ग्वार", "sarson": "सरसों", "moong": "मूंग", "isabgol": "ईसबगोल"}

    for sp, n_rows in (("train", 30), ("val", 8), ("synth_test", 8)):
        rows: List[Dict[str, Any]] = []
        for i in range(n_rows):
            m = mandis[i % len(mandis)]
            c = crops[(i * 3) % len(crops)]
            tc = {"intent": "mandi_price", "crop": c, "mandi": m, "day": "today"}
            tr = execute_tool_call(tc)
            clean = f"आज {m_hi[m]} मंडी में {c_hi[c]} रो ताजा भाव कतरो चाल रह्यो है सा?"
            noisy = f"आज {m_hi[m]} मंडि में {c_hi[c]} रो भाओ कतरो चाल रह्यो है"
            price_val = tr.get("modal_price_inr") or tr.get("price_modal_inr") or tr.get("modal_inr") or 24500
            rows.append(
                {
                    "id": f"{sp}_{i:03d}",
                    "split": sp,
                    "intent": "mandi_price",
                    "clean_text": clean,
                    "noisy_asr": noisy,
                    "tool_call": tc,
                    "tool_call_text": f"<tool_call>{json.dumps(tc, separators=(',', ':'))}</tool_call>",
                    "tool_result_text": format_tool_result(tr),
                    "reply_text": f"<reply>आज {m_hi[m]} मंडी में {c_hi[c]} रो भाव {price_val} रुपया प्रति क्विंटल है।</reply>",
                    "system_prompt": TWO_STEP_SYSTEM_PROMPT,
                }
            )
        (base_dir / f"{sp}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
    return base_dir


def test_arm_d_random_preserves_exact_targets_honest_destruction_and_companions(tmp_path: Path) -> None:
    p2_dir = _make_sample_p2_dir(tmp_path / "p2_src")
    arm_d_dir = tmp_path / "arm_d"
    arm_dr_dir = tmp_path / "arm_d_random"
    fake_gold = tmp_path / "fake_gold_100.jsonl"
    fake_gold.write_text(
        "\n".join(
            json.dumps({"id": f"fg_{k:03d}", "transcript_marwari": f"कृत्रिम परीक्षण वाक्य संख्या {k} बिलकुल अलग पाठ"}, ensure_ascii=False)
            for k in range(100)
        ) + "\n",
        encoding="utf-8",
    )

    rep_d = build_realistic_vaani_noise_dataset(
        source_dir=p2_dir,
        out_dir=arm_d_dir,
        vaani_model=RealisticVAANINoiseModel.default_fallback(),
        gold_jsonl=fake_gold,
        seed=42,
        max_train_clarify_relabel_frac=0.20,
    )
    # Require non-empty relabels so destruction & companion checks are actually exercised (Codex m3 / Claude Minor)
    assert rep_d["splits"]["train"]["relabelled_clarify_count"] >= 1

    rep_dr = build_matched_random_realistic_dataset(
        arm_d_dir=arm_d_dir,
        out_dir=arm_dr_dir,
        gold_jsonl=fake_gold,
        seed=42,
    )

    assert rep_dr["gold_leakage_hits"] == 0
    for sp in ("train", "val", "synth_test"):
        assert rep_dr["splits"][sp]["targets_match_arm_d"] is True
        assert rep_dr["splits"][sp]["targets_sha256"] == rep_d["splits"][sp]["targets_sha256"]
        assert len(rep_dr["splits"][sp]["sft_targets_sha256"]) == 64
        assert "p95_abs_row_edit_err" in rep_dr["splits"][sp]
        assert "max_abs_row_edit_err" in rep_dr["splits"][sp]
        assert rep_dr["splits"][sp]["relabelled_clarify_count"] == rep_d["splits"][sp]["relabelled_clarify_count"]
        assert "strata" in rep_dr["splits"][sp]
        assert "edits_per_entity_slot_abs_diff" in rep_dr["splits"][sp]

    src_train = [json.loads(l) for l in (arm_d_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    out_train = [json.loads(l) for l in (arm_dr_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    relabelled_checked = 0
    for s_r, o_r in zip(src_train, out_train):
        assert o_r["tool_call"] == s_r["tool_call"]
        assert o_r["reply_text"] == s_r["reply_text"]
        if s_r.get("relabelled_clarify"):
            relabelled_checked += 1
            dest, surv, uns = detect_destroyed_slots_all(o_r["clean_text"], o_r["noisy_asr"], o_r["original_tool_call"])
            assert not uns
            assert sorted(dest) == sorted(s_r["destroyed_slots"])
            for sk in ("crop", "mandi", "district", "scheme", "issue"):
                if sk in o_r["tool_call"] and str(o_r["tool_call"][sk]).strip():
                    want_vals = sorted(x.strip() for x in str(o_r["tool_call"][sk]).split(",") if x.strip())
                    assert sorted(surv.get(sk, [])) == want_vals
    assert relabelled_checked >= 1


def test_r2b_manifest_provenance_and_posthoc_eval_hardening(tmp_path: Path) -> None:
    specs = [
        {"name": "gemma_v1_realistic_s43", "group": "gemma_v1_realistic", "seed": 43, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/a1", "adapter_revision": "1" * 40},
        {"name": "gemma_v1_realistic_s44", "group": "gemma_v1_realistic", "seed": 44, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/a2", "adapter_revision": "2" * 40},
        {"name": "gemma_v2_realistic_s43", "group": "gemma_v2_realistic", "seed": 43, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/a3", "adapter_revision": "3" * 40},
        {"name": "gemma_v2_realistic_s44", "group": "gemma_v2_realistic", "seed": 44, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/a4", "adapter_revision": "4" * 40},
        {"name": "gemma_v1_realistic_random_s42", "group": "gemma_v1_realistic_random", "seed": 42, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/a5", "adapter_revision": "5" * 40},
        {"name": "gemma_v1_realistic_random_s43", "group": "gemma_v1_realistic_random", "seed": 43, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/a6", "adapter_revision": "6" * 40},
        {"name": "gemma_v1_realistic_random_s44", "group": "gemma_v1_realistic_random", "seed": 44, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/a7", "adapter_revision": "7" * 40},
    ]
    validated = validate_r2b_manifest(specs, require_pinned_revisions=True)
    assert len(validated) == 7

    # Codex B3: swapped arm names MUST fail canonical name invariant!
    bad_names = json.loads(json.dumps(specs))
    bad_names[0]["name"], bad_names[1]["name"] = bad_names[1]["name"], bad_names[0]["name"]
    with pytest.raises(ValueError, match="canonical name violation"):
        validate_r2b_manifest(bad_names)

    # Provenance fetcher covering BOTH sft_metrics.json AND dataset_provenance.json
    ds_map = {
        "gemma_v1_realistic": (f"{PINNED_P2_V1_REV}_arm_d", PINNED_ARM_D_TRAIN_TARGETS_SHA256, PINNED_R1_VAL_TARGETS_SHA256),
        "gemma_v1_realistic_random": (f"{PINNED_P2_V1_REV}_arm_d_random", PINNED_ARM_D_TRAIN_TARGETS_SHA256, PINNED_R1_VAL_TARGETS_SHA256),
        "gemma_v2_realistic": (f"{PINNED_P2_V2_REV}_arm_f", PINNED_ARM_F_TRAIN_TARGETS_SHA256, PINNED_P2_V2_VAL_TARGETS_SHA256),
    }
    artifacts: Dict[tuple, bytes] = {}
    for sp in validated:
        ds_r, tr_s, vl_s = ds_map[sp["group"]]
        tr_f, vl_f = PINNED_R2B_DATASET_FILE_SHA256[sp["group"]]
        artifacts[(sp["adapter"], sp["adapter_revision"], "artifacts/sft_metrics.json")] = json.dumps(
            {
                "model_id": PINNED_GEMMA_BASE,
                "model_revision": PINNED_GEMMA_REV,
                "seed": sp["seed"],
                "input_field": "noisy_asr",
                "max_seq_len": 1024,
                "global_opt_steps": 846,
                "selected_checkpoint_opt_step": 846,
                "checkpoint_select": "final",
                "batch_size": 8,
                "grad_accum": 2,
                "epochs": 3,
                "lora_r": 32,
                "lora_alpha": 64,
                "lr": 2e-4,
                "dropped_train_count": 0,
                "dropped_val_count": 0,
                "retained_train_dialogues": 4500,
                "retained_val_dialogues": 500,
                "dataset_revision": ds_r,
                "train_targets_sha256": tr_s,
                "val_targets_sha256": vl_s,
            }
        ).encode("utf-8")
        artifacts[(sp["adapter"], sp["adapter_revision"], "artifacts/dataset_provenance.json")] = json.dumps(
            {"train_jsonl_sha256": tr_f, "val_jsonl_sha256": vl_f}
        ).encode("utf-8")

    fetcher = lambda a, r, fn: artifacts[(a, r, fn)]
    prov = verify_r2b_adapter_provenance(validated, artifact_fetcher=fetcher)
    assert len(prov) == 7

    # Codex M2: selected_checkpoint_opt_step=1 or wrong model_revision MUST fail!
    bad_step_artifacts = dict(artifacts)
    m0 = json.loads(bad_step_artifacts[("Ved-iitm/a1", "1" * 40, "artifacts/sft_metrics.json")].decode())
    m0["selected_checkpoint_opt_step"] = 1
    bad_step_artifacts[("Ved-iitm/a1", "1" * 40, "artifacts/sft_metrics.json")] = json.dumps(m0).encode()
    with pytest.raises(ValueError, match="selected_checkpoint_opt_step"):
        verify_r2b_adapter_provenance(validated, artifact_fetcher=lambda a, r, fn: bad_step_artifacts[(a, r, fn)])

    # Claude M1: wrong train_jsonl_sha256 (wrong input bytes despite same target hash!) MUST fail!
    bad_ds_artifacts = dict(artifacts)
    bad_ds_artifacts[("Ved-iitm/a5", "5" * 40, "artifacts/dataset_provenance.json")] = json.dumps(
        {"train_jsonl_sha256": "deadbeef", "val_jsonl_sha256": "deadbeef"}
    ).encode()
    with pytest.raises(ValueError, match="train_jsonl_sha256"):
        verify_r2b_adapter_provenance(validated, artifact_fetcher=lambda a, r, fn: bad_ds_artifacts[(a, r, fn)])

    # End-to-end synthetic post-hoc eval verifying fingerprint lock, 3-metric baseline check, numerical 3-seed means, s43/s44 sensitivity
    hashes = verify_frozen_scorer_hashes()
    items = [
        {
            "id": f"g_{i:02d}",
            "speaker_id": "spk_01",
            "intent": "clarify",
            "difficulty": "ambiguous",
            "clean_text": "भाव बताओ सा",
            "p1_asr": "भाओ बताओ सा",
            "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]},
        }
        for i in range(6)
    ]
    asr_p = tmp_path / "asr.jsonl"
    asr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")
    fp = _compute_eval_input_fingerprint(items, hashes)

    base_dir = tmp_path / "baseline"
    base_dir.mkdir()
    base_arms: Dict[str, Any] = {}
    for arm_name, grp, sd in REQUIRED_BASELINE_ARMS:
        # Give clean=0/6, learned/random=3/6, realistic_s42=6/6 so numerical 3-seed means are distinct!
        n_ok = 0 if grp == "gemma_v1_clean" else (6 if grp in ("gemma_v1_realistic", "gemma_v2_realistic") else 3)
        tr_rows = [
            {
                "id": it["id"],
                "breakdown_core": {
                    "task_success": idx < n_ok,
                    "key_entities_match": idx < n_ok,
                    "slot_f1": 1.0 if idx < n_ok else 0.0,
                },
            }
            for idx, it in enumerate(items)
        ]
        (base_dir / f"p1_predictions_{arm_name}.jsonl").write_text("\n".join(json.dumps(r) for r in tr_rows) + "\n", encoding="utf-8")
        (base_dir / f"clean_predictions_{arm_name}.jsonl").write_text("\n".join(json.dumps(r) for r in tr_rows) + "\n", encoding="utf-8")
        rate = n_ok / 6.0
        ov = {"task_success_core": rate, "key_entity_acc": rate, "slot_f1_core": rate}
        base_arms[arm_name] = {"name": arm_name, "group": grp, "seed": sd, "clean": {"overall": ov}, "p1_asr": {"overall": ov}}

    (base_dir / "round2_eval_summary.json").write_text(
        json.dumps({"eval_split": "gold100", "n_items": len(items), "eval_input_fingerprint": fp, "scorer_hashes": hashes, "arms": base_arms}),
        encoding="utf-8",
    )

    # Negative fingerprint check (Codex m3 / Claude Minor)
    mut_asr = tmp_path / "asr_mut.jsonl"
    mut_asr.write_text("\n".join(json.dumps({**r, "p1_asr": "बदला इनपुट"}, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="eval_input_fingerprint mismatch"):
        run_r2b_posthoc_eval(
            arm_specs=validated,
            asr_jsonl_path=mut_asr,
            baseline_eval_dir=base_dir,
            out_dir=tmp_path / "fail_fp",
            eval_split="gold100",
            verify_pinned_baseline_sha=False,
            artifact_fetcher=fetcher,
        )

    def _stub_factory(base_model_dir: str, adapter_dir: Any, **_kw: Any):
        # Give Arm D/F s43/44 100% pass and Arm D-random 0% pass to verify numerical 3-seed deltas!
        is_rand = str(adapter_dir) in ("Ved-iitm/a5", "Ved-iitm/a6", "Ved-iitm/a7")

        def _gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
            if is_rand:
                return ['<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ करजो सा।</reply>' for _ in batch_msgs]
            return ['<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कृपया फसल अर मंडी बताओ सा।</reply>' for _ in batch_msgs]

        return _gen, (lambda: None)

    out_dir = tmp_path / "r2b_out"
    summ = run_r2b_posthoc_eval(
        arm_specs=validated,
        asr_jsonl_path=asr_p,
        baseline_eval_dir=base_dir,
        out_dir=out_dir,
        eval_split="gold100",
        verify_pinned_baseline_sha=False,
        artifact_fetcher=fetcher,
        slm_factory=_stub_factory,
    )
    assert summ["posthoc_exploratory_only"] is True
    assert summ["all_3seed_groups"]["gemma_v1_clean"]["p1_task_mean"] == pytest.approx(0.0)
    assert summ["all_3seed_groups"]["gemma_v1_learned"]["p1_task_mean"] == pytest.approx(0.5)
    assert summ["all_3seed_groups"]["gemma_v1_realistic"]["p1_task_mean"] == pytest.approx(1.0)
    assert summ["all_3seed_groups"]["gemma_v1_realistic_random"]["p1_task_mean"] == pytest.approx(0.0)
    assert summ["posthoc_comparisons"]["gemma_v1_realistic_vs_gemma_v1_realistic_random"]["seed_mean_delta"] == pytest.approx(1.0)
    assert summ["s43_s44_only_sensitivity"]["s43_s44_v1_realistic_vs_v1_realistic_random"]["seed_mean_delta"] == pytest.approx(1.0)
    assert "gemma_v1_realistic_vs_gemma_v1_realistic_random" in summ["posthoc_holm_bonferroni"]["adjusted_pvalues"]


def test_day_companion_audit_and_pinned_trace_blob_and_parity_probe(tmp_path: Path) -> None:
    import random

    # 1. Codex M3: `day` companion preservation & contradiction detection on relabelled clarify rows
    assert _check_day_companion("कल नागौर मंडी में जीरा रो भाव बताओ", "कल नागौर मंडि में ज़घध रो भाओ बताओ", "yesterday") is True
    assert _check_day_companion("कल नागौर मंडी में जीरा रो भाव बताओ", "नगौर मंडि में ज़घध रो भाओ बताओ", "yesterday") is False
    assert _check_day_companion("आज नागौर मंडी में जीरा रो भाव बताओ", "कल रो नागौर मंडी में जीरा रो भाव बताओ", "today") is False

    cand, _st = apply_matched_random_realistic_destroyed(
        clean_text="कल नागौर मंडी में जीरा रो ताजा भाव बताओ सा",
        target_edits=8,
        op_weights=(0.45, 0.25, 0.30),
        original_tool_call={"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "yesterday"},
        relabeled_tool_call={"intent": "clarify", "missing": ["crop"], "mandi": "nagaur", "day": "yesterday"},
        target_destroyed_slots=["crop"],
        rng=random.Random(7),
    )
    assert _check_day_companion("कल नागौर मंडी में जीरा रो ताजा भाव बताओ सा", cand, "yesterday") is True

    # 2. Codex M1: swapping two items preserving all 3 means MUST fail git blob SHA-1 verification!
    tr_p = tmp_path / "p1_predictions_gemma_v1_clean_s42.jsonl"
    tr_p.write_text('{"id":"g_00","breakdown_core":{"task_success":true}}\n{"id":"g_01","breakdown_core":{"task_success":false}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="git blob SHA-1 mismatch"):
        verify_baseline_trace_blob_sha1(tr_p, "gold100", tr_p.name)
    assert len(_git_blob_sha1(tr_p.read_bytes())) == 40

    # 3. Claude M5 + Minor: parity probe rejects offsetting item swaps preserving aggregate rate & writes atomically ONLY on pass
    hashes = verify_frozen_scorer_hashes()
    items = [
        {
            "id": f"d_{i:02d}",
            "speaker_id": "spk_01",
            "intent": "clarify",
            "difficulty": "ambiguous",
            "clean_text": f"भाव बताओ सा {i}",
            "p1_asr": f"भाओ बताओ सा {i}",
            "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]},
        }
        for i in range(4)
    ]
    asr_p = tmp_path / "dev_asr.jsonl"
    asr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")
    fp = _compute_eval_input_fingerprint(items, hashes)
    bdir = tmp_path / "dev_base"
    bdir.mkdir()
    # Reference: items 0,1 pass; items 2,3 fail -> aggregate 0.50
    ref_rows = [
        {"id": it["id"], "breakdown_core": {"task_success": idx < 2, "key_entities_match": idx < 2, "slot_f1": 1.0 if idx < 2 else 0.0}}
        for idx, it in enumerate(items)
    ]
    (bdir / "p1_predictions_gemma_v1_realistic_s42.jsonl").write_text("\n".join(json.dumps(r) for r in ref_rows) + "\n", encoding="utf-8")
    (bdir / "clean_predictions_gemma_v1_realistic_s42.jsonl").write_text("\n".join(json.dumps(r) for r in ref_rows) + "\n", encoding="utf-8")
    ov = {"task_success_core": 0.5, "key_entity_acc": 0.5, "slot_f1_core": 0.5}
    (bdir / "round2_eval_summary.json").write_text(
        json.dumps(
            {
                "eval_split": "dev60",
                "n_items": 4,
                "eval_input_fingerprint": fp,
                "scorer_hashes": hashes,
                "arms": {
                    "gemma_v1_realistic_s42": {
                        "base_model": PINNED_GEMMA_BASE,
                        "base_revision": PINNED_GEMMA_REV,
                        "adapter": "Ved-iitm/x",
                        "adapter_revision": "9" * 40,
                        "clean": {"overall": ov},
                        "p1_asr": {"overall": ov},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def _swapped_factory(**_kw: Any):
        # Returns items 0,1 FAIL and items 2,3 PASS -> same 0.50 aggregate, 0% item agreement!
        def _gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
            out = []
            for m in batch_msgs:
                u = m[-1]["content"]
                if "2" in u or "3" in u:
                    out.append('<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कृपया फसल अर मंडी बताओ सा।</reply>')
                else:
                    out.append('<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ करजो सा।</reply>')
            return out

        return _gen, (lambda: None)

    probe_out = tmp_path / "dev60_parity_probe.json"
    with pytest.raises(RuntimeError, match="parity probe FAILED"):
        run_dev60_environment_parity_probe(
            asr_jsonl_path=asr_p,
            baseline_eval_dir=bdir,
            verify_pinned_baseline_sha=False,
            out_json_path=probe_out,
            slm_factory=_swapped_factory,
        )
    # Atomic invariant: failed probe MUST leave zero output JSON file!
    assert not probe_out.exists()

    def _matching_factory(**_kw: Any):
        def _gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
            out = []
            for m in batch_msgs:
                u = m[-1]["content"]
                if "0" in u or "1" in u:
                    out.append('<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कृपया फसल अर मंडी बताओ सा।</reply>')
                else:
                    out.append('<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ करजो सा।</reply>')
            return out

        return _gen, (lambda: None)

    ok_res = run_dev60_environment_parity_probe(
        asr_jsonl_path=asr_p,
        baseline_eval_dir=bdir,
        verify_pinned_baseline_sha=False,
        out_json_path=probe_out,
        slm_factory=_matching_factory,
    )
    assert ok_res["parity_passed"] is True
    assert ok_res["p1_item_match_rate"] == 1.0
    assert probe_out.exists() and json.loads(probe_out.read_text(encoding="utf-8"))["parity_passed"] is True
