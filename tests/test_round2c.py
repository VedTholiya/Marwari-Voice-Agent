"""Offline regression tests for Round-2c post-hoc mechanism & cross-family closer."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.evals.run_r2_eval import (
    PINNED_GEMMA_BASE,
    PINNED_GEMMA_REV,
    PINNED_P2_V1_REV,
    PINNED_QWEN3_BASE,
    PINNED_QWEN3_REV,
    PINNED_R1_TRAIN_TARGETS_SHA256,
    PINNED_R1_VAL_TARGETS_SHA256,
    _compute_eval_input_fingerprint,
    verify_frozen_scorer_hashes,
)
from src.evals.run_r2b_posthoc import PINNED_ARM_D_TRAIN_TARGETS_SHA256
from src.evals.run_r2c_posthoc import (
    PINNED_ARM_D_ADAPTERS,
    PINNED_R2C_BASELINE_BLOB_SHA1,
    PINNED_R2C_DATASET_FILE_SHA256,
    REQUIRED_R2_BASELINE_ARMS,
    REQUIRED_R2B_BASELINE_ARMS,
    run_dev60_dual_parity_probe,
    run_r2c_posthoc_eval,
    validate_r2c_manifest,
    verify_r2c_adapter_provenance,
    verify_r2c_baseline_blob_sha1,
)


def _make_r2c_specs() -> List[Dict[str, Any]]:
    return [
        {"name": "gemma_v1_realistic_norelabel_s42", "group": "gemma_v1_realistic_norelabel", "seed": 42, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/c1", "adapter_revision": "1" * 40},
        {"name": "gemma_v1_realistic_norelabel_s43", "group": "gemma_v1_realistic_norelabel", "seed": 43, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/c2", "adapter_revision": "2" * 40},
        {"name": "gemma_v1_realistic_norelabel_s44", "group": "gemma_v1_realistic_norelabel", "seed": 44, "base_model": PINNED_GEMMA_BASE, "base_revision": PINNED_GEMMA_REV, "adapter": "Ved-iitm/c3", "adapter_revision": "3" * 40},
        {"name": "qwen3_v1_realistic_s42", "group": "qwen3_v1_realistic", "seed": 42, "base_model": PINNED_QWEN3_BASE, "base_revision": PINNED_QWEN3_REV, "adapter": "Ved-iitm/c4", "adapter_revision": "4" * 40},
        {"name": "qwen3_v1_realistic_s43", "group": "qwen3_v1_realistic", "seed": 43, "base_model": PINNED_QWEN3_BASE, "base_revision": PINNED_QWEN3_REV, "adapter": "Ved-iitm/c5", "adapter_revision": "5" * 40},
        {"name": "qwen3_v1_realistic_s44", "group": "qwen3_v1_realistic", "seed": 44, "base_model": PINNED_QWEN3_BASE, "base_revision": PINNED_QWEN3_REV, "adapter": "Ved-iitm/c6", "adapter_revision": "6" * 40},
    ]


def _make_r2c_artifacts(specs: List[Dict[str, Any]]) -> Dict[tuple, bytes]:
    artifacts: Dict[tuple, bytes] = {}
    for sp in specs:
        grp = sp["group"]
        tr_f, vl_f = PINNED_R2C_DATASET_FILE_SHA256[grp]
        is_qwen = grp == "qwen3_v1_realistic"
        artifacts[(sp["adapter"], sp["adapter_revision"], "artifacts/sft_metrics.json")] = json.dumps(
            {
                "model_id": PINNED_QWEN3_BASE if is_qwen else PINNED_GEMMA_BASE,
                "model_revision": PINNED_QWEN3_REV if is_qwen else PINNED_GEMMA_REV,
                "seed": sp["seed"],
                "input_field": "noisy_asr",
                "max_seq_len": 1280 if is_qwen else 1024,
                "global_opt_steps": 1527 if is_qwen else 846,
                "selected_checkpoint_opt_step": 1527 if is_qwen else 846,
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
                "retained_train_count": 8144 if is_qwen else 4500,
                "dataset_revision": f"{PINNED_P2_V1_REV}_arm_d" if is_qwen else f"{PINNED_P2_V1_REV}_arm_d_norelabel",
                "train_targets_sha256": PINNED_ARM_D_TRAIN_TARGETS_SHA256 if is_qwen else PINNED_R1_TRAIN_TARGETS_SHA256,
                "val_targets_sha256": PINNED_R1_VAL_TARGETS_SHA256,
            }
        ).encode("utf-8")
        artifacts[(sp["adapter"], sp["adapter_revision"], "artifacts/dataset_provenance.json")] = json.dumps(
            {"train_jsonl_sha256": tr_f, "val_jsonl_sha256": vl_f}
        ).encode("utf-8")
    return artifacts


def test_r2c_manifest_and_provenance_validation(tmp_path: Path) -> None:
    specs = _make_r2c_specs()
    validated = validate_r2c_manifest(specs, require_pinned_revisions=True)
    assert len(validated) == 6

    # Swapped canonical name rejected
    bad_name = json.loads(json.dumps(specs))
    bad_name[0]["name"], bad_name[1]["name"] = bad_name[1]["name"], bad_name[0]["name"]
    with pytest.raises(ValueError, match="canonical name violation"):
        validate_r2c_manifest(bad_name)

    # Wrong base model for Qwen3 family rejected
    bad_base = json.loads(json.dumps(specs))
    bad_base[3]["base_model"] = PINNED_GEMMA_BASE
    with pytest.raises(ValueError, match="must use"):
        validate_r2c_manifest(bad_base)

    arts = _make_r2c_artifacts(validated)
    prov = verify_r2c_adapter_provenance(validated, artifact_fetcher=lambda a, r, fn: arts[(a, r, fn)])
    assert len(prov) == 6
    assert prov["qwen3_v1_realistic_s42"]["global_opt_steps"] == 1527
    assert prov["gemma_v1_realistic_norelabel_s42"]["global_opt_steps"] == 846

    # Wrong retained_train_count on Qwen3 Arm D (e.g. 8460 instead of 8144) rejected!
    bad_q = dict(arts)
    mq = json.loads(bad_q[("Ved-iitm/c4", "4" * 40, "artifacts/sft_metrics.json")].decode())
    mq["retained_train_count"] = 8460
    bad_q[("Ved-iitm/c4", "4" * 40, "artifacts/sft_metrics.json")] = json.dumps(mq).encode()
    with pytest.raises(ValueError, match="retained_train_count"):
        verify_r2c_adapter_provenance(validated, artifact_fetcher=lambda a, r, fn: bad_q[(a, r, fn)])

    # Wrong train_jsonl_sha256 rejected!
    bad_ds = dict(arts)
    bad_ds[("Ved-iitm/c1", "1" * 40, "artifacts/dataset_provenance.json")] = json.dumps(
        {"train_jsonl_sha256": "deadbeef", "val_jsonl_sha256": "deadbeef"}
    ).encode()
    with pytest.raises(ValueError, match="train_jsonl_sha256"):
        verify_r2c_adapter_provenance(validated, artifact_fetcher=lambda a, r, fn: bad_ds[(a, r, fn)])

    # Verify 74 total pinned baseline blobs (37 dev60 + 37 gold100)
    assert len(PINNED_R2C_BASELINE_BLOB_SHA1["dev60"]) == 37
    assert len(PINNED_R2C_BASELINE_BLOB_SHA1["gold100"]) == 37

    # Swapped trace file rejected by pinned HF git blob SHA-1 check
    tr_p = tmp_path / "p1_predictions_qwen3_v1_learned_s42.jsonl"
    tr_p.write_text('{"id":"x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="git blob SHA-1 mismatch"):
        verify_r2c_baseline_blob_sha1(tr_p, "gold100", tr_p.name)


def test_r2c_dual_parity_probe_and_end_to_end_eval_with_e5(tmp_path: Path) -> None:
    hashes = verify_frozen_scorer_hashes()
    items = [
        {
            "id": f"it_{i:02d}",
            "speaker_id": "spk_01",
            "intent": "clarify",
            "difficulty": "ambiguous",
            "clean_text": f"भाव बताओ सा {i}",
            "p1_asr": f"भाओ बताओ सा {i}",
            "p1_nbest": [
                {"rank": r, "text": f"भाओ बताओ सा {i} विकल्प {r}", "score": -0.1 * (r + 1), "score_source": "sequences_scores"}
                for r in range(5)
            ],
            "tool_call": {"intent": "clarify", "missing": ["crop", "mandi"]},
        }
        for i in range(4)
    ]

    def _build_split_fixtures(split_lbl: str):
        asr_p = tmp_path / f"{split_lbl}_asr.jsonl"
        asr_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n", encoding="utf-8")
        fp = _compute_eval_input_fingerprint(items, hashes)
        r2_dir = tmp_path / f"{split_lbl}_r2"
        r2b_dir = tmp_path / f"{split_lbl}_r2b"
        r2_dir.mkdir()
        r2b_dir.mkdir()

        def _write_arms(arms_seq, target_dir):
            out_arms = {}
            for an, grp, sd in arms_seq:
                n_ok = 2 if grp in ("gemma_v1_realistic", "qwen3_v1_learned") else (0 if "clean" in grp else 1)
                tr_rows = [
                    {
                        "id": it["id"],
                        "intent": it["intent"],
                        "pred_turn1": '<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कृपया बताओ सा।</reply>' if idx < n_ok else '<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ सा।</reply>',
                        "tool_result": None,
                        "breakdown_core": {
                            "task_success": idx < n_ok,
                            "key_entities_match": idx < n_ok,
                            "slot_f1": 1.0 if idx < n_ok else 0.0,
                            "intent_match": idx < n_ok,
                            "slot_exact": idx < n_ok,
                        },
                    }
                    for idx, it in enumerate(items)
                ]
                (target_dir / f"p1_predictions_{an}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tr_rows) + "\n", encoding="utf-8")
                (target_dir / f"clean_predictions_{an}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in tr_rows) + "\n", encoding="utf-8")
                rate = n_ok / 4.0
                ov = {"task_success_core": rate, "key_entity_acc": rate, "slot_f1_core": rate}
                arm_d_pins = {s["name"]: (s["adapter"], s["adapter_revision"]) for s in PINNED_ARM_D_ADAPTERS}
                ad_repo, ad_rev = arm_d_pins.get(an, (f"Ved-iitm/{an}", "9" * 40))
                out_arms[an] = {
                    "name": an,
                    "group": grp,
                    "seed": sd,
                    "base_model": PINNED_QWEN3_BASE if grp.startswith("qwen3") else PINNED_GEMMA_BASE,
                    "base_revision": PINNED_QWEN3_REV if grp.startswith("qwen3") else PINNED_GEMMA_REV,
                    "adapter": ad_repo,
                    "adapter_revision": ad_rev,
                    "clean": {"overall": ov},
                    "p1_asr": {"overall": ov},
                }
            return out_arms

        r2_arms = _write_arms(REQUIRED_R2_BASELINE_ARMS, r2_dir)
        r2b_arms = _write_arms(REQUIRED_R2B_BASELINE_ARMS, r2b_dir)
        (r2_dir / "round2_eval_summary.json").write_text(
            json.dumps({"eval_split": split_lbl, "n_items": 4, "eval_input_fingerprint": fp, "scorer_hashes": hashes, "arms": r2_arms}),
            encoding="utf-8",
        )
        (r2b_dir / f"round2b_posthoc_{split_lbl}_summary.json").write_text(
            json.dumps({"eval_split": split_lbl, "n_items": 4, "eval_input_fingerprint": fp, "scorer_hashes": hashes, "new_arms": r2b_arms}),
            encoding="utf-8",
        )
        return asr_p, r2_dir, r2b_dir

    dev_asr, dev_r2, dev_r2b = _build_split_fixtures("dev60")
    gold_asr, gold_r2, gold_r2b = _build_split_fixtures("gold100")

    # 1. Dual parity probe rejects swapped Qwen3 outputs and leaves NO output file!
    probe_out = tmp_path / "dual_probe.json"

    def _bad_qwen_factory(base_model_dir: str, **_kw: Any):
        def _gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
            out = []
            for m in batch_msgs:
                u = m[-1]["content"]
                # Match Gemma (0,1 pass), swap Qwen3 (2,3 pass -> same 0.50 aggregate, 0% item match!)
                ok = ("2" in u or "3" in u) if base_model_dir == PINNED_QWEN3_BASE else ("0" in u or "1" in u)
                if ok:
                    out.append('<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कृपया फसल अर मंडी बताओ सा।</reply>')
                else:
                    out.append('<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ करजो सा।</reply>')
            return out

        return _gen, (lambda: None)

    with pytest.raises(RuntimeError, match="dual parity probe FAILED"):
        run_dev60_dual_parity_probe(
            asr_jsonl_path=dev_asr,
            baseline_r2_dir=dev_r2,
            verify_pinned_baseline_sha=False,
            out_json_path=probe_out,
            slm_factory=_bad_qwen_factory,
        )
    assert not probe_out.exists()

    def _good_factory(**_kw: Any):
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

    ok_probe = run_dev60_dual_parity_probe(
        asr_jsonl_path=dev_asr,
        baseline_r2_dir=dev_r2,
        verify_pinned_baseline_sha=False,
        out_json_path=probe_out,
        slm_factory=_good_factory,
    )
    assert ok_probe["parity_passed"] is True
    assert set(ok_probe["arms"].keys()) == {"gemma_v1_realistic_s42", "qwen3_v1_learned_s42"}
    assert probe_out.exists()

    # 2. End-to-end Dev-60 (writes E5 receipt) -> Gold-100 (consumes receipt, risk_coverage_curve=None,
    #    forces theta != 0.75 and asserts memoization prevents double SLM inference + rejects tampered receipt!)
    specs = validate_r2c_manifest(_make_r2c_specs())
    arts = _make_r2c_artifacts(specs)
    fetcher = lambda a, r, fn: arts[(a, r, fn)]
    e5_gen_calls: Dict[str, int] = {}

    def _eval_factory(base_model_dir: str, adapter_dir: str, **_kw: Any):
        always_pass = base_model_dir == PINNED_QWEN3_BASE

        def _gen(batch_msgs: Any, max_new_tokens: int = 256) -> List[str]:
            e5_gen_calls[adapter_dir] = e5_gen_calls.get(adapter_dir, 0) + 1
            out = []
            for m in batch_msgs:
                u = m[-1]["content"]
                if always_pass or ("0" in u or "1" in u):
                    out.append('<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>\n<reply>कृपया फसल अर मंडी बताओ सा।</reply>')
                else:
                    out.append('<tool_call>{"intent":"out_of_scope","reason":"x"}</tool_call>\n<reply>माफ करजो सा।</reply>')
            return out

        return _gen, (lambda: None)

    dev_out = tmp_path / "out_dev60"
    dev_summ = run_r2c_posthoc_eval(
        arm_specs=specs,
        asr_jsonl_path=dev_asr,
        baseline_r2_dir=dev_r2,
        baseline_r2b_dir=dev_r2b,
        out_dir=dev_out,
        eval_split="dev60",
        verify_pinned_baseline_sha=False,
        artifact_fetcher=fetcher,
        slm_factory=_eval_factory,
    )
    receipt_p = dev_out / "r2c_dev_abstention_receipt.json"
    assert receipt_p.exists()
    rec_json = json.loads(receipt_p.read_text(encoding="utf-8"))
    # All 5 hypotheses agree unanimously here -> Dev selects theta=0.0 (strictly != 0.75, exercising 2-theta path!)
    assert rec_json["pooled_selected_threshold"] == 0.0
    assert rec_json["coverage_gate_met"] is True
    assert dev_summ["all_3seed_groups"]["qwen3_v1_realistic"]["p1_task_mean"] == pytest.approx(1.0)
    assert dev_summ["all_3seed_groups"]["gemma_v1_realistic_norelabel"]["p1_task_mean"] == pytest.approx(0.5)

    # Tampered receipt (manually edited pooled_selected_threshold inconsistent with pooled_curve) MUST fail closed!
    bad_rec_p = tmp_path / "bad_receipt.json"
    bad_rec = json.loads(json.dumps(rec_json))
    bad_rec["pooled_selected_threshold"] = 0.75
    bad_rec_p.write_text(json.dumps(bad_rec), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match pooled_curve selection"):
        run_r2c_posthoc_eval(
            arm_specs=specs,
            asr_jsonl_path=gold_asr,
            baseline_r2_dir=gold_r2,
            baseline_r2b_dir=gold_r2b,
            out_dir=tmp_path / "out_gold_tampered",
            eval_split="gold100",
            dev_abstention_receipt_path=bad_rec_p,
            verify_pinned_baseline_sha=False,
            artifact_fetcher=fetcher,
            slm_factory=_eval_factory,
        )

    # Gold-100 without receipt MUST fail closed!
    with pytest.raises(ValueError, match="dev-abstention-receipt"):
        run_r2c_posthoc_eval(
            arm_specs=specs,
            asr_jsonl_path=gold_asr,
            baseline_r2_dir=gold_r2,
            baseline_r2b_dir=gold_r2b,
            out_dir=tmp_path / "out_gold_fail",
            eval_split="gold100",
            verify_pinned_baseline_sha=False,
            artifact_fetcher=fetcher,
            slm_factory=_eval_factory,
        )

    e5_gen_calls.clear()
    gold_out = tmp_path / "out_gold100"
    gold_summ = run_r2c_posthoc_eval(
        arm_specs=specs,
        asr_jsonl_path=gold_asr,
        baseline_r2_dir=gold_r2,
        baseline_r2b_dir=gold_r2b,
        out_dir=gold_out,
        eval_split="gold100",
        dev_abstention_receipt_path=receipt_p,
        verify_pinned_baseline_sha=False,
        artifact_fetcher=fetcher,
        slm_factory=_eval_factory,
    )
    assert gold_summ["posthoc_exploratory_only"] is True
    assert gold_summ["e5_nbest_arm_d"]["risk_coverage_curve"] is None
    pts_3 = gold_summ["e5_nbest_arm_d"]["frozen_operating_points_3seed_mean"]
    assert set(pts_3.keys()) == {"r2_frozen_0.75", "dev60_arm_d_selected"}
    # Memoization proof: each Arm D seed called gen_fn ONCE for 20 prompts (1 batch at BS=32), NOT twice!
    for arm_d_sp in PINNED_ARM_D_ADAPTERS:
        assert e5_gen_calls[arm_d_sp["adapter"]] == 1
        assert (gold_out / f"nbest_traces_{arm_d_sp['name']}_uniform.jsonl").exists()
        assert (gold_out / f"nbest_traces_{arm_d_sp['name']}_dev60_arm_d_selected_uniform.jsonl").exists()
    assert gold_summ["posthoc_comparisons"]["qwen3_v1_realistic_vs_qwen3_v1_learned"]["seed_mean_delta"] == pytest.approx(0.5)
    assert len(gold_summ["posthoc_holm_bonferroni"]["adjusted_pvalues"]) == 6


def test_r2c_shell_script_ast_and_ledger_resume_contract(tmp_path: Path) -> None:
    sh_p = Path("scripts/run_r2c_posthoc.sh")
    sh = sh_p.read_text(encoding="utf-8")
    blocks = re.findall(r"<<'([A-Z0-9_]+)'[^\n]*\n(.*?)\n\1\b", sh, flags=re.DOTALL)
    assert len(blocks) >= 10
    for _tag, code in blocks:
        ast.parse(code)
    by_tag = {t: c for t, c in blocks}

    bad_l = tmp_path / "bad.jsonl"
    bad_l.write_text('{"name":"qwen3_v1_realistic_s42"\n', encoding="utf-8")
    r1 = subprocess.run([sys.executable, "-", str(bad_l)], input=by_tag["PYLEDGER_PRE"], text=True, capture_output=True)
    assert r1.returncode != 0
    r2 = subprocess.run(
        [sys.executable, "-", str(bad_l), "qwen3_v1_realistic_s42", "qwen3_v1_realistic", "42", "Ved-iitm/x"],
        input=by_tag["PYSKIP"],
        text=True,
        capture_output=True,
    )
    assert r2.returncode not in (0, 10)

    good_l = tmp_path / "good.jsonl"
    good_l.write_text(
        json.dumps(
            {
                "name": "qwen3_v1_realistic_s42",
                "group": "qwen3_v1_realistic",
                "seed": 42,
                "base_model": PINNED_QWEN3_BASE,
                "base_revision": PINNED_QWEN3_REV,
                "adapter": "Ved-iitm/r2-qwen3-4b-v1-realistic-s42",
                "adapter_revision": "a" * 40,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    r3 = subprocess.run([sys.executable, "-", str(good_l)], input=by_tag["PYLEDGER_PRE"], text=True, capture_output=True)
    assert r3.returncode == 0
    r4 = subprocess.run(
        [sys.executable, "-", str(good_l), "qwen3_v1_realistic_s43", "qwen3_v1_realistic", "43", "Ved-iitm/r2-qwen3-4b-v1-realistic-s43"],
        input=by_tag["PYSKIP"],
        text=True,
        capture_output=True,
    )
    assert r4.returncode == 10
