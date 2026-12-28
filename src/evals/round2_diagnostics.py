"""
Stage 0 Blind Aggregate Diagnostics for Round-1 P4a Results (Zero Gold Contamination).

STRICT FIREWALL:
  - Reads ONLY opaque `id`, coarse categorical metadata (`intent`, `speaker_id`, `difficulty`),
    and boolean/numeric score fields (`breakdown_core`, `breakdown_all_slots`) from local verified
    P4a prediction JSONLs.
  - NEVER reads, stores, logs, or prints `ref_text`, `input_text`, `pred_turn1`, `pred_turn2`,
    `gold_tool_call`, or individual `gold_xxx` example IDs.

Computes:
  1. Paired Difference-in-Differences (Clean-vs-ASR interaction) 95% bootstrap CIs (2,000 resamples)
     for `noisy_sft vs clean_sft`, `noisy_sft_rl vs clean_sft`, and `noisy_sft_rl vs noisy_sft`
     under BOTH P1-ASR and Zero-Shot-ASR views (core task, all-slot task, core slot F1, key entity).
  2. Exact reconciled 2x2 Clean-vs-P1-ASR failure decomposition per arm and per intent (fixing the
     mislabeled 31-vs-29 aggregate breakdown flagged in post-P4 strategy reviews).
  3. Actionable (n=90) vs non-actionable (n=10) and Turn-1 vs Turn-2 failure breakdowns.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.evals.run_eval_suite import exact_mcnemar_pvalue, paired_bootstrap_ci
from src.evals.tools_mock import ACTION_INTENTS

DEFAULT_P4A_DIR = (
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "p4a_verified_d93e01fe"
    / "runs"
    / "p4a_20261228_fce5b0a"
)

ALLOWED_SCORE_FIELDS = frozenset({"id", "intent", "speaker_id", "difficulty", "breakdown_core", "breakdown_all_slots"})


def _require_bool(mapping: Dict[str, Any], key: str, ctx: str) -> bool:
    if key not in mapping:
        raise ValueError(f"Missing required boolean score field {key!r} in {ctx}")
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(f"Expected bool for {key!r} in {ctx}, got {type(val).__name__}: {val!r}")
    return val


def _require_float(mapping: Dict[str, Any], key: str, ctx: str) -> float:
    if key not in mapping:
        raise ValueError(f"Missing required float score field {key!r} in {ctx}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected numeric score for {key!r} in {ctx}, got {type(val).__name__}: {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite float for {key!r} in {ctx}, got {val!r}")
    return fval


def load_blind_score_rows(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load ONLY aggregate-safe score booleans/floats keyed by opaque row ID with strict type validation.
    Drops every text, prompt, transcript, and model prediction field immediately on parse.
    """
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Verified prediction JSONL not found: {jsonl_path}")
    out: Dict[str, Dict[str, Any]] = {}
    with open(jsonl_path, encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            rid = str(raw["id"])
            ctx = f"{jsonl_path.name}:{line_num}"
            if rid in out:
                raise ValueError(f"Duplicate row id in {ctx}")
            bd_core = raw.get("breakdown_core")
            bd_all = raw.get("breakdown_all_slots")
            if not isinstance(bd_core, dict) or not isinstance(bd_all, dict):
                raise ValueError(f"Missing breakdown dicts in {ctx}")
            out[rid] = {
                "intent": str(raw["intent"]),
                "speaker_id": str(raw.get("speaker_id", "unknown")),
                "difficulty": str(raw.get("difficulty", "unknown")),
                "task_core": _require_bool(bd_core, "task_success", ctx),
                "task_all": _require_bool(bd_all, "task_success", ctx),
                "slot_f1_core": _require_float(bd_core, "slot_f1", ctx),
                "key_entity": _require_bool(bd_core, "key_entities_match", ctx),
                "intent_match": _require_bool(bd_core, "intent_match", ctx),
                "schema_valid": _require_bool(bd_core, "schema_valid", ctx),
                "slot_exact_core": _require_bool(bd_core, "slot_exact", ctx),
                "raw_factual_grounded": _require_bool(bd_core, "raw_factual_grounded", ctx),
                "voice_style_ok": _require_bool(bd_core, "voice_style_ok", ctx),
                "oos_clarify_flip": _require_bool(bd_core, "oos_clarify_flip", ctx)
                if "oos_clarify_flip" in bd_core
                else False,
            }
    return out


def paired_did_bootstrap_ci(
    a_clean: Sequence[float],
    a_asr: Sequence[float],
    b_clean: Sequence[float],
    b_asr: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """
    Paired Difference-in-Differences (interaction) bootstrap 95% CI:
      penalty_a = mean(a_asr - a_clean)
      penalty_b = mean(b_asr - b_clean)
      did = penalty_b - penalty_a = (b_asr - a_asr) - (b_clean - a_clean)

    Positive `did` means arm B shrinks the ASR penalty relative to arm A (ASR-specific gain).
    Negative `did` means arm B gained more on clean text than on ASR transcripts.
    """
    n = len(a_clean)
    if not (n == len(a_asr) == len(b_clean) == len(b_asr)):
        raise ValueError("All four paired score sequences must have equal length.")
    if n == 0:
        return {
            "n": 0,
            "clean_delta_b_minus_a": None,
            "asr_delta_b_minus_a": None,
            "penalty_a": None,
            "penalty_b": None,
            "did": None,
            "ci_low": None,
            "ci_high": None,
            "p_two_sided_boot": None,
        }

    ac = np.asarray(a_clean, dtype=np.float64)
    aa = np.asarray(a_asr, dtype=np.float64)
    bc = np.asarray(b_clean, dtype=np.float64)
    ba = np.asarray(b_asr, dtype=np.float64)

    pen_a = aa - ac
    pen_b = ba - bc
    did_vec = pen_b - pen_a  # identical to (ba - aa) - (bc - ac)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_did = did_vec[idx].mean(axis=1)
    boot_pen_a = pen_a[idx].mean(axis=1)
    boot_pen_b = pen_b[idx].mean(axis=1)

    p_pos = float(np.mean(boot_did >= 0.0))
    p_neg = float(np.mean(boot_did <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "n": n,
        "clean_delta_b_minus_a": round(float((bc - ac).mean()), 4),
        "asr_delta_b_minus_a": round(float((ba - aa).mean()), 4),
        "penalty_a": round(float(pen_a.mean()), 4),
        "penalty_a_ci": [
            round(float(np.quantile(boot_pen_a, alpha / 2.0)), 4),
            round(float(np.quantile(boot_pen_a, 1.0 - alpha / 2.0)), 4),
        ],
        "penalty_b": round(float(pen_b.mean()), 4),
        "penalty_b_ci": [
            round(float(np.quantile(boot_pen_b, alpha / 2.0)), 4),
            round(float(np.quantile(boot_pen_b, 1.0 - alpha / 2.0)), 4),
        ],
        "did": round(float(did_vec.mean()), 4),
        "ci_low": round(float(np.quantile(boot_did, alpha / 2.0)), 4),
        "ci_high": round(float(np.quantile(boot_did, 1.0 - alpha / 2.0)), 4),
        "p_two_sided_boot": round(p_two, 4),
    }


def reconcile_clean_vs_asr_quadrants(
    clean_rows: Dict[str, Dict[str, Any]],
    asr_rows: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute exact, mutually exclusive 2x2 Clean-vs-ASR failure counts overall and per intent,
    plus Turn-1 vs Turn-2 failure attribution and actionable-vs-nonactionable splits.
    """
    common_ids = sorted(set(clean_rows.keys()) & set(asr_rows.keys()))
    if len(common_ids) != len(clean_rows) or len(common_ids) != len(asr_rows):
        raise ValueError("Clean and ASR row populations do not match.")

    quad_totals: Counter[str] = Counter()
    quad_by_intent: Dict[str, Counter[str]] = defaultdict(Counter)
    clean_fail_by_intent: Counter[str] = Counter()
    asr_fail_by_intent: Counter[str] = Counter()

    # Failure stage decomposition on ASR failures (Turn-1 slot/schema/intent vs Turn-2 grounding/style)
    asr_fail_stages: Counter[str] = Counter()
    clean_fail_stages: Counter[str] = Counter()

    actionable_clean = 0
    actionable_asr = 0
    actionable_n = 0
    non_actionable_clean = 0
    non_actionable_asr = 0
    non_actionable_n = 0

    for rid in common_ids:
        cr = clean_rows[rid]
        ar = asr_rows[rid]
        intent = cr["intent"]
        c_ok = cr["task_core"]
        a_ok = ar["task_core"]

        if intent in ACTION_INTENTS:
            actionable_n += 1
            actionable_clean += int(c_ok)
            actionable_asr += int(a_ok)
        else:
            non_actionable_n += 1
            non_actionable_clean += int(c_ok)
            non_actionable_asr += int(a_ok)

        if c_ok and a_ok:
            q = "pass_both"
        elif c_ok and not a_ok:
            q = "pass_clean_fail_asr"
        elif (not c_ok) and a_ok:
            q = "fail_clean_pass_asr"
        else:
            q = "fail_both"

        quad_totals[q] += 1
        quad_by_intent[q][intent] += 1

        if not c_ok:
            clean_fail_by_intent[intent] += 1
            if not cr["schema_valid"]:
                clean_fail_stages["turn1_schema_invalid"] += 1
            elif not cr["intent_match"]:
                clean_fail_stages["turn1_wrong_intent"] += 1
            elif not cr["key_entity"]:
                clean_fail_stages["turn1_key_entity_mismatch"] += 1
            elif not cr["slot_exact_core"]:
                clean_fail_stages["turn1_secondary_core_slot_mismatch"] += 1
            elif not cr["raw_factual_grounded"]:
                clean_fail_stages["turn2_ungrounded_reply"] += 1
            elif not cr["voice_style_ok"]:
                clean_fail_stages["turn2_voice_style_fail"] += 1
            else:
                clean_fail_stages["turn2_other_or_uninformative"] += 1

        if not a_ok:
            asr_fail_by_intent[intent] += 1
            if not ar["schema_valid"]:
                asr_fail_stages["turn1_schema_invalid"] += 1
            elif not ar["intent_match"]:
                asr_fail_stages["turn1_wrong_intent"] += 1
            elif not ar["key_entity"]:
                asr_fail_stages["turn1_key_entity_mismatch"] += 1
            elif not ar["slot_exact_core"]:
                asr_fail_stages["turn1_secondary_core_slot_mismatch"] += 1
            elif not ar["raw_factual_grounded"]:
                asr_fail_stages["turn2_ungrounded_reply"] += 1
            elif not ar["voice_style_ok"]:
                asr_fail_stages["turn2_voice_style_fail"] += 1
            else:
                asr_fail_stages["turn2_other_or_uninformative"] += 1

    assert sum(quad_totals.values()) == len(common_ids)
    assert sum(clean_fail_by_intent.values()) == quad_totals["fail_clean_pass_asr"] + quad_totals["fail_both"]
    assert sum(asr_fail_by_intent.values()) == quad_totals["pass_clean_fail_asr"] + quad_totals["fail_both"]

    return {
        "n_items": len(common_ids),
        "clean_pass": quad_totals["pass_both"] + quad_totals["pass_clean_fail_asr"],
        "asr_pass": quad_totals["pass_both"] + quad_totals["fail_clean_pass_asr"],
        "quadrants": {
            q: int(quad_totals[q])
            for q in ("pass_both", "pass_clean_fail_asr", "fail_clean_pass_asr", "fail_both")
        },
        "quadrants_by_intent": {
            q: dict(sorted(quad_by_intent[q].items()))
            for q in ("pass_both", "pass_clean_fail_asr", "fail_clean_pass_asr", "fail_both")
        },
        "total_clean_fail": int(sum(clean_fail_by_intent.values())),
        "total_clean_fail_by_intent": dict(sorted(clean_fail_by_intent.items())),
        "total_asr_fail": int(sum(asr_fail_by_intent.values())),
        "total_asr_fail_by_intent": dict(sorted(asr_fail_by_intent.items())),
        "clean_fail_stages": dict(sorted(clean_fail_stages.items())),
        "asr_fail_stages": dict(sorted(asr_fail_stages.items())),
        "actionable_subset": {
            "n": actionable_n,
            "clean_pass": actionable_clean,
            "asr_pass": actionable_asr,
        },
        "non_actionable_subset": {
            "n": non_actionable_n,
            "clean_pass": non_actionable_clean,
            "asr_pass": non_actionable_asr,
        },
    }


def compute_round1_blind_diagnostics(
    p4a_dir: Path = DEFAULT_P4A_DIR,
    seed: int = 42,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Compute all Stage-0 blind aggregate Round-1 interaction & reconciliation metrics."""
    arms = ("clean_sft", "noisy_sft", "noisy_sft_rl")
    views = ("gold_clean", "gold_p1", "gold_zeroshot")
    scores: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    for arm in arms:
        scores[arm] = {}
        for view in views:
            fpath = p4a_dir / f"{view}_predictions_{arm}.jsonl"
            scores[arm][view] = load_blind_score_rows(fpath)

    common_ids = sorted(scores["clean_sft"]["gold_clean"].keys())
    for arm in arms:
        for view in views:
            if sorted(scores[arm][view].keys()) != common_ids:
                raise ValueError(f"Population mismatch in {arm}/{view}")

    did_results: Dict[str, Any] = {}
    pairs = (
        ("clean_sft", "noisy_sft"),
        ("clean_sft", "noisy_sft_rl"),
        ("noisy_sft", "noisy_sft_rl"),
    )
    for asr_view, asr_label in (("gold_p1", "p1_asr"), ("gold_zeroshot", "zs_asr")):
        did_results[asr_label] = {}
        for arm_a, arm_b in pairs:
            comp_key = f"{arm_b}_vs_{arm_a}"
            block: Dict[str, Any] = {}
            for metric_key in ("task_core", "task_all", "slot_f1_core", "key_entity"):
                ac = [float(scores[arm_a]["gold_clean"][i][metric_key]) for i in common_ids]
                aa = [float(scores[arm_a][asr_view][i][metric_key]) for i in common_ids]
                bc = [float(scores[arm_b]["gold_clean"][i][metric_key]) for i in common_ids]
                ba = [float(scores[arm_b][asr_view][i][metric_key]) for i in common_ids]
                block[metric_key] = paired_did_bootstrap_ci(ac, aa, bc, ba, n_boot=n_boot, seed=seed)
            # Also direct clean-text McNemar & bootstrap CI
            c_bool_a = [bool(scores[arm_a]["gold_clean"][i]["task_core"]) for i in common_ids]
            c_bool_b = [bool(scores[arm_b]["gold_clean"][i]["task_core"]) for i in common_ids]
            block["clean_task_core_paired"] = {
                **paired_bootstrap_ci([float(x) for x in c_bool_a], [float(x) for x in c_bool_b], n_boot=n_boot, seed=seed),
                "mcnemar": exact_mcnemar_pvalue(c_bool_a, c_bool_b),
            }
            did_results[asr_label][comp_key] = block

    reconciliation = {
        arm: reconcile_clean_vs_asr_quadrants(scores[arm]["gold_clean"], scores[arm]["gold_p1"])
        for arm in arms
    }

    return {
        "source_dir": str(p4a_dir),
        "n_items": len(common_ids),
        "n_boot": n_boot,
        "seed": seed,
        "firewall_note": "Aggregate-only score extraction; zero prompt or prediction strings inspected.",
        "diff_in_diff": did_results,
        "reconciled_failure_decomposition": reconciliation,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Blind aggregate Round-1 Diff-in-Diff CI & failure reconciliation.")
    parser.add_argument("--p4a-dir", type=Path, default=DEFAULT_P4A_DIR)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/round2_stage0/round1_did_reconciliation.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)

    summary = compute_round1_blind_diagnostics(args.p4a_dir, seed=args.seed, n_boot=args.n_boot)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Saved aggregate-only Round-1 diagnostics -> {args.output_json}")
    for view_label in ("p1_asr", "zs_asr"):
        d = summary["diff_in_diff"][view_label]["noisy_sft_vs_clean_sft"]["task_core"]
        print(
            f"  DiD noisy_sft vs clean_sft ({view_label}, core task): "
            f"clean_delta={d['clean_delta_b_minus_a']:+.4f}, asr_delta={d['asr_delta_b_minus_a']:+.4f}, "
            f"DiD={d['did']:+.4f} (95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}], boot p={d['p_two_sided_boot']})"
        )
    for arm in ("clean_sft", "noisy_sft", "noisy_sft_rl"):
        rec = summary["reconciled_failure_decomposition"][arm]
        print(
            f"  {arm}: quads={rec['quadrants']} | actionable_p1={rec['actionable_subset']['asr_pass']}/{rec['actionable_subset']['n']} "
            f"| fail_both_by_intent={rec['quadrants_by_intent']['fail_both']} "
            f"| total_clean_fail({rec['total_clean_fail']})={rec['total_clean_fail_by_intent']}"
        )


if __name__ == "__main__":
    main()
