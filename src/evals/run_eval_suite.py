"""
Phase P4a — Hardened 3-Layer Evaluation Suite on Untouched Human Gold-100 & Held-Out Synthetic Test.

Hardened after dual Codex + Claude pre-MI300X red-team audits:
  - HF audio decoding uses `Audio(decode=False)` + SoundFile bytes path (no TorchCodec crash — B1/B2).
  - Real stop-ID resolution via `_resolve_stop_ids(tokenizer)` from `grpo_gemma.py` (no AttributeError — B1).
  - Canonical 100-ID Gold-100 verification (`gold_001`..`gold_100`); preview runs never touch production paths.
  - Strict cardinality, unique-ID, and identical-population assertions across all arms (M1).
  - Dual-granularity scoring: `functional_core` (`CORE_SLOTS_BY_INTENT`), `all_slots_normalized`,
    `raw_slot_exact`, PLUS separate `raw_factual_grounding_rate` vs entity-gated `grounded_task_rate`.
  - Statistical rigor: prespecified primary comparison (`noisy_sft` vs `clean_sft` on `gold_p1_asr` core),
    Holm-Bonferroni adjusted p-values across secondary tests, full-precision exact McNemar p-values,
    paired bootstrap 95% CIs on Layer-1 ASR (P1 vs Zero-shot WER/CER/DEER) and ASR-to-ASR downstream gain.
  - Layer-3 serving profile: stratified 24-clip sample across all 6 intents, actual generated token IDs,
    separate 1-turn vs 2-turn latencies, paired per-clip end-to-end (`asr_ms[i] + slm_ms[i]`) median/p95,
    AND merged-LoRA vs unmerged-LoRA output parity & task-delta verification.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from src.asr.eval_asr import evaluate_asr
from src.data.synth_farmer import DEFAULT_GOLD_JSONL, GoldLeakageGuard
from src.demo.agent_pipeline import format_tool_call_tag, parse_tool_call_tag
from src.evals.tools_mock import (
    ACTION_INTENTS,
    execute_tool_call,
    format_tool_result,
    validate_tool_call_schema,
)
from src.slm.eval_sft import (
    TURN1_MAX_NEW_TOKENS,
    TURN2_MAX_NEW_TOKENS,
    evaluate_casual_greeting_holdout,
    generate_batch_greedy,
    run_counterfactual_grounding_probe,
)
from src.slm.grpo_gemma import _resolve_stop_ids
from src.slm.rewards import (
    CASUAL_OOS_GREETINGS,
    normalize_tool_call_for_eval,
    score_rollout,
)
from src.slm.sft_gemma import (
    DEFAULT_MODEL_ID,
    TWO_STEP_SYSTEM_PROMPT,
    load_jsonl,
    native_bf16_supported,
    render_chat,
    resolve_chat_template_policy,
    seed_everything,
)

DEFAULT_WHISPER_BASE = "openai/whisper-large-v3-turbo"
CANONICAL_GOLD_COUNT = 100


# ---- Statistical Primitives (Zero Black Boxes, Pure Python / NumPy) ----


def exact_mcnemar_pvalue(ok_a: Sequence[bool], ok_b: Sequence[bool]) -> Dict[str, Any]:
    """
    Exact two-sided McNemar binomial test on paired binary outcomes (`ok_a` vs `ok_b`).
    Preserves full IEEE-754 precision (never rounds small p-values to 0.0 — Codex Minor).
    """
    if len(ok_a) != len(ok_b):
        raise ValueError(f"Paired lengths differ: {len(ok_a)} != {len(ok_b)}")
    b = sum(1 for a, x in zip(ok_a, ok_b) if (not a) and bool(x))
    c = sum(1 for a, x in zip(ok_a, ok_b) if bool(a) and (not x))
    n = b + c
    if n == 0:
        return {"b_only_wins": 0, "a_only_wins": 0, "discordant": 0, "p_value": 1.0}
    k_lo = min(b, c)
    tail_num = sum(math.comb(n, k) for k in range(k_lo + 1))
    p_val = min(1.0, 2.0 * math.ldexp(float(tail_num), -n))
    return {
        "b_only_wins": b,
        "a_only_wins": c,
        "discordant": n,
        "p_value": float(p_val),
    }


def holm_bonferroni_adjust(p_values: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down familywise error rate adjustment across named hypotheses."""
    if not p_values:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(ordered):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[name] = float(running_max)
    return adjusted


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """
    Deterministic paired bootstrap confidence interval for `delta = mean(b) - mean(a)`.
    Raises on length mismatch; returns None fields on empty inputs (Codex Minor).
    """
    if len(vals_a) != len(vals_b):
        raise ValueError(f"Paired bootstrap lengths differ: {len(vals_a)} != {len(vals_b)}")
    if not vals_a:
        return {"mean_a": None, "mean_b": None, "delta": None, "ci_low": None, "ci_high": None}
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = b - a
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "delta": round(float(diffs.mean()), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def paired_asr_bootstrap_ci(
    gold_items: Sequence[Dict[str, Any]],
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired clip-level bootstrap 95% CI for corpus-level WER, CER, and DEER deltas (`b - a`)
    comparing Phase P1 Whisper vs Zero-shot Whisper on the exact same Gold clips (Claude M5).
    """
    if not (len(gold_items) == len(hyps_a) == len(hyps_b)) or not gold_items:
        raise ValueError("Aligned non-empty gold_items, hyps_a, and hyps_b are required.")
    n = len(gold_items)
    # Precompute exact per-clip numerator/denominator tuples so corpus micro-average bootstrap is fast!
    a_stats = [
        evaluate_asr([it["clean_text"]], [h], [it.get("domain_entities") or []])
        for it, h in zip(gold_items, hyps_a)
    ]
    b_stats = [
        evaluate_asr([it["clean_text"]], [h], [it.get("domain_entities") or []])
        for it, h in zip(gold_items, hyps_b)
    ]

    def _clip_counts(st_list: Sequence[Dict[str, Any]], items: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w_ed = np.array([s["subs"] + s["dels"] + s["ins"] for s in st_list], dtype=np.float64)
        w_ref = np.array([s["ref_words"] for s in st_list], dtype=np.float64)
        # Recompute exact char ref length from normalized text for micro-CER
        from src.asr.eval_asr import normalize_devanagari

        c_ref = np.array([max(1, len(normalize_devanagari(it["clean_text"]).replace(" ", ""))) for it in items], dtype=np.float64)
        c_ed = np.array([s["cer"] * cr for s, cr in zip(st_list, c_ref)], dtype=np.float64)
        e_miss = np.array([s.get("entities_missed", 0) for s in st_list], dtype=np.float64)
        e_tot = np.array([s.get("entities_total", 0) for s in st_list], dtype=np.float64)
        return w_ed, w_ref, c_ed, c_ref, e_miss, e_tot

    aw_e, aw_r, ac_e, ac_r, ae_m, ae_t = _clip_counts(a_stats, gold_items)
    bw_e, bw_r, bc_e, bc_r, be_m, be_t = _clip_counts(b_stats, gold_items)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    def _micro_ci(num_a: np.ndarray, den_a: np.ndarray, num_b: np.ndarray, den_b: np.ndarray) -> Dict[str, Optional[float]]:
        tot_den = float(den_a.sum())
        if tot_den <= 0:
            return {"mean_a": None, "mean_b": None, "delta": None, "ci_low": None, "ci_high": None}
        pt_a = float(num_a.sum() / tot_den)
        pt_b = float(num_b.sum() / float(den_b.sum()))
        ba = num_a[idx].sum(axis=1) / np.maximum(1.0, den_a[idx].sum(axis=1))
        bb = num_b[idx].sum(axis=1) / np.maximum(1.0, den_b[idx].sum(axis=1))
        d = bb - ba
        return {
            "mean_a": round(pt_a, 4),
            "mean_b": round(pt_b, 4),
            "delta": round(pt_b - pt_a, 4),
            "ci_low": round(float(np.quantile(d, alpha / 2.0)), 4),
            "ci_high": round(float(np.quantile(d, 1.0 - alpha / 2.0)), 4),
        }

    return {
        "n_clips": n,
        "wer_delta_p1_minus_zs": _micro_ci(aw_e, aw_r, bw_e, bw_r),
        "cer_delta_p1_minus_zs": _micro_ci(ac_e, ac_r, bc_e, bc_r),
        "deer_delta_p1_minus_zs": _micro_ci(ae_m, ae_t, be_m, be_t),
    }


def _assert_unique_and_aligned(
    traces_a: Sequence[Dict[str, Any]],
    traces_b: Sequence[Dict[str, Any]],
    label_a: str,
    label_b: str,
) -> List[str]:
    ids_a = [r["id"] for r in traces_a]
    ids_b = [r["id"] for r in traces_b]
    if len(set(ids_a)) != len(ids_a):
        raise ValueError(f"Duplicate item IDs in arm '{label_a}'!")
    if len(set(ids_b)) != len(ids_b):
        raise ValueError(f"Duplicate item IDs in arm '{label_b}'!")
    if set(ids_a) != set(ids_b):
        raise ValueError(
            f"Population mismatch between '{label_a}' (n={len(ids_a)}) and '{label_b}' (n={len(ids_b)})!"
        )
    return sorted(ids_a)


def build_head_to_head_comparisons(
    arm_traces: Dict[str, List[Dict[str, Any]]],
    pairs: Sequence[Tuple[str, str]] = (
        ("clean_sft", "noisy_sft"),
        ("noisy_sft", "noisy_sft_rl"),
        ("clean_sft", "noisy_sft_rl"),
    ),
    primary_pair: str = "noisy_sft_vs_clean_sft",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute exact paired bootstrap 95% CIs + exact McNemar p-values + Holm-Bonferroni adjusted p-values
    across strictly identical ID populations (Codex M1 / Claude M5).
    """
    out: Dict[str, Any] = {}
    secondary_pvals: Dict[str, float] = {}

    for arm_a, arm_b in pairs:
        if arm_a not in arm_traces or arm_b not in arm_traces:
            continue
        common_ids = _assert_unique_and_aligned(arm_traces[arm_a], arm_traces[arm_b], arm_a, arm_b)
        map_a = {r["id"]: r for r in arm_traces[arm_a]}
        map_b = {r["id"]: r for r in arm_traces[arm_b]}

        ts_core_a = [bool(map_a[i]["breakdown_core"]["task_success"]) for i in common_ids]
        ts_core_b = [bool(map_b[i]["breakdown_core"]["task_success"]) for i in common_ids]
        ts_all_a = [bool(map_a[i]["breakdown_all_slots"]["task_success"]) for i in common_ids]
        ts_all_b = [bool(map_b[i]["breakdown_all_slots"]["task_success"]) for i in common_ids]
        sf1_core_a = [float(map_a[i]["breakdown_core"]["slot_f1"]) for i in common_ids]
        sf1_core_b = [float(map_b[i]["breakdown_core"]["slot_f1"]) for i in common_ids]
        sf1_all_a = [float(map_a[i]["breakdown_all_slots"]["slot_f1"]) for i in common_ids]
        sf1_all_b = [float(map_b[i]["breakdown_all_slots"]["slot_f1"]) for i in common_ids]
        raw_grd_a = [float(map_a[i]["breakdown_core"]["raw_factual_grounded"]) for i in common_ids]
        raw_grd_b = [float(map_b[i]["breakdown_core"]["raw_factual_grounded"]) for i in common_ids]

        comp_key = f"{arm_b}_vs_{arm_a}"
        mc_core = exact_mcnemar_pvalue(ts_core_a, ts_core_b)
        mc_all = exact_mcnemar_pvalue(ts_all_a, ts_all_b)
        if comp_key != primary_pair:
            secondary_pvals[f"{comp_key}:core"] = mc_core["p_value"]
        secondary_pvals[f"{comp_key}:all_slots"] = mc_all["p_value"]

        out[comp_key] = {
            "n_paired": len(common_ids),
            "is_prespecified_primary": comp_key == primary_pair,
            "task_success_core": {
                **paired_bootstrap_ci([float(x) for x in ts_core_a], [float(x) for x in ts_core_b], seed=seed),
                "mcnemar": mc_core,
            },
            "task_success_all_slots": {
                **paired_bootstrap_ci([float(x) for x in ts_all_a], [float(x) for x in ts_all_b], seed=seed),
                "mcnemar": mc_all,
            },
            "slot_f1_core": paired_bootstrap_ci(sf1_core_a, sf1_core_b, seed=seed),
            "slot_f1_all": paired_bootstrap_ci(sf1_all_a, sf1_all_b, seed=seed),
            "raw_factual_grounding": paired_bootstrap_ci(raw_grd_a, raw_grd_b, seed=seed),
        }

    holm_adj = holm_bonferroni_adjust(secondary_pvals)
    for comp_key, cd in out.items():
        if f"{comp_key}:core" in holm_adj:
            cd["task_success_core"]["mcnemar"]["p_value_holm"] = holm_adj[f"{comp_key}:core"]
        else:
            cd["task_success_core"]["mcnemar"]["p_value_holm"] = cd["task_success_core"]["mcnemar"]["p_value"]
        cd["task_success_all_slots"]["mcnemar"]["p_value_holm"] = holm_adj[f"{comp_key}:all_slots"]
    return out


# ---- Gold-100 Normalization, TorchCodec-Free Audio Decode & Integrity Checks ----


def rms_normalize_audio(
    wav: np.ndarray,
    target_dbfs: float = -18.0,
    peak_limit: float = 0.95,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Deterministic peak-limited RMS gain normalization toward `target_dbfs` (capped at `peak_limit`).
    Returns `(normalized_wav, stats_dict)` recording exact raw_dbfs, achieved_dbfs, gain_db, and peak_limited flag.
    """
    arr = np.asarray(wav, dtype=np.float32)
    if arr.size == 0:
        return arr, {"raw_rms_dbfs": None, "achieved_rms_dbfs": None, "gain_db": 0.0, "peak_limited": False}
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < 1e-7:
        return arr.copy(), {"raw_rms_dbfs": -140.0, "achieved_rms_dbfs": -140.0, "gain_db": 0.0, "peak_limited": False}
    raw_dbfs = 20.0 * math.log10(rms)
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    peak = float(np.max(np.abs(arr)))
    peak_limited = False
    if peak * gain > peak_limit:
        gain = peak_limit / max(peak, 1e-9)
        peak_limited = True
    out = np.clip(arr * gain, -1.0, 1.0).astype(np.float32)
    ach_rms = float(np.sqrt(np.mean(out * out)))
    ach_dbfs = 20.0 * math.log10(max(ach_rms, 1e-12))
    return out, {
        "raw_rms_dbfs": round(raw_dbfs, 2),
        "achieved_rms_dbfs": round(ach_dbfs, 2),
        "gain_db": round(20.0 * math.log10(max(gain, 1e-12)), 2),
        "peak_limited": peak_limited,
    }


def _decode_hf_audio_entry_soundfile(audio_obj: Any, clip_id: str) -> Tuple[np.ndarray, int]:
    """
    Decode an HF `Audio(decode=False)` dict (`{'bytes': ..., 'path': ...}`) or already-decoded dict
    strictly via SoundFile (zero TorchCodec dependency — fixes Codex B2 / Claude B1!).
    """
    import soundfile as sf
    from src.data.gold_recorder import TARGET_SAMPLE_RATE, resample_to_mono_16k

    if isinstance(audio_obj, dict):
        if audio_obj.get("bytes") is not None:
            arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=True)
            mono = resample_to_mono_16k(arr, int(sr), TARGET_SAMPLE_RATE)
            return mono, TARGET_SAMPLE_RATE
        if audio_obj.get("array") is not None:
            arr_f = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate") or TARGET_SAMPLE_RATE)
            if arr_f.ndim == 1:
                arr_f = arr_f[:, None]
            mono = resample_to_mono_16k(arr_f, sr, TARGET_SAMPLE_RATE)
            return mono, TARGET_SAMPLE_RATE
        if audio_obj.get("path"):
            arr, sr = sf.read(str(audio_obj["path"]), dtype="float32", always_2d=True)
            mono = resample_to_mono_16k(arr, int(sr), TARGET_SAMPLE_RATE)
            return mono, TARGET_SAMPLE_RATE
    raise ValueError(f"Unsupported or empty audio entry for clip '{clip_id}': {type(audio_obj)}")


def gold_row_to_eval_record(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize a Gold-100 row from EITHER HF dataset (`transcript`, `expected_slots_json`) OR local JSONL
    (`transcript_marwari`, `expected_slots`) into a validated flat-slot evaluation record.
    """
    clip_id = str(row["id"]).strip()
    intent = str(row["intent"]).strip()
    ref_text = str(row.get("transcript") or row.get("transcript_marwari") or "").strip()
    if not ref_text:
        raise ValueError(f"Gold row '{clip_id}' missing Marwari reference transcript.")

    raw_slots = row.get("expected_slots")
    if raw_slots is None and row.get("expected_slots_json") is not None:
        raw_slots = json.loads(str(row["expected_slots_json"]))
    if not isinstance(raw_slots, dict):
        raise ValueError(f"Gold row '{clip_id}' missing dict expected_slots.")

    tool_call = {"intent": intent, **raw_slots}
    ok, err = validate_tool_call_schema(tool_call)
    if not ok:
        raise ValueError(f"Gold row '{clip_id}' failed strict 6-intent schema check: {err} ({tool_call})")

    tool_result = execute_tool_call(tool_call) if intent in ACTION_INTENTS else None
    domain_entities = list(row.get("domain_entities") or [])
    return {
        "id": clip_id,
        "speaker_id": str(row.get("speaker_id") or "unknown").strip(),
        "intent": intent,
        "difficulty": str(row.get("difficulty") or "unknown").strip(),
        "clean_text": ref_text,
        "english_gloss": str(row.get("english_gloss") or "").strip(),
        "tool_call": tool_call,
        "tool_result": tool_result,
        "domain_entities": domain_entities,
    }


def _canonical_gold_ids() -> Set[str]:
    if DEFAULT_GOLD_JSONL.exists():
        return {str(r["id"]).strip() for r in load_jsonl(DEFAULT_GOLD_JSONL)}
    return {f"gold_{i:03d}" for i in range(1, CANONICAL_GOLD_COUNT + 1)}


def load_gold_dataset_with_audio(
    gold_repo: Optional[str] = None,
    gold_revision: Optional[str] = None,
    gold_local_jsonl: Optional[str] = None,
    require_full_gold: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Tuple[np.ndarray, int]], Dict[str, Any]]:
    """
    Load Gold-100 metadata + 16 kHz mono float32 waveforms via SoundFile (`Audio(decode=False)` on HF).
    Fail-closed when `require_full_gold=True`: requires exact 100 canonical Gold IDs (`gold_001`..`gold_100`).
    """
    items: List[Dict[str, Any]] = []
    waveforms: List[Tuple[np.ndarray, int]] = []
    meta: Dict[str, Any] = {}

    if gold_local_jsonl:
        import soundfile as sf
        from src.data.gold_recorder import TARGET_SAMPLE_RATE, resample_to_mono_16k, resolve_existing_audio

        jsonl_p = Path(gold_local_jsonl)
        base_dir = jsonl_p.parent
        for row in load_jsonl(jsonl_p):
            audio_p = resolve_existing_audio(base_dir, str(row.get("audio_file") or f"audio/{row['id']}.wav"))
            if audio_p is None or not audio_p.exists():
                continue
            arr, sr = sf.read(str(audio_p), dtype="float32", always_2d=True)
            mono = resample_to_mono_16k(arr, int(sr), TARGET_SAMPLE_RATE)
            if mono.size == 0 or not np.isfinite(mono).all():
                raise ValueError(f"Corrupt or empty local Gold audio: {audio_p}")
            items.append(gold_row_to_eval_record(row))
            waveforms.append((mono, TARGET_SAMPLE_RATE))
        meta = {"source": "local", "path": str(jsonl_p), "revision": None}
    else:
        if not gold_repo:
            raise ValueError("Either --gold-repo or --gold-local-jsonl must be provided.")
        from datasets import Audio, load_dataset
        from huggingface_hub import HfApi

        resolved_rev = gold_revision or HfApi().repo_info(repo_id=gold_repo, repo_type="dataset").sha
        ds = load_dataset(gold_repo, split="train", revision=resolved_rev)
        if "audio" in ds.column_names:
            ds = ds.cast_column("audio", Audio(decode=False))
        for row in ds:
            mono, sr = _decode_hf_audio_entry_soundfile(row["audio"], str(row.get("id", "?")))
            if mono.size == 0 or not np.isfinite(mono).all():
                raise ValueError(f"Corrupt or empty HF Gold audio for clip '{row.get('id')}'.")
            items.append(gold_row_to_eval_record(row))
            waveforms.append((mono, sr))
        meta = {"source": "hf_hub", "repo": gold_repo, "revision": resolved_rev}

    paired = sorted(zip(items, waveforms), key=lambda x: x[0]["id"])
    items = [p[0] for p in paired]
    waveforms = [p[1] for p in paired]

    seen_ids = [it["id"] for it in items]
    if len(set(seen_ids)) != len(seen_ids):
        raise ValueError("Duplicate clip IDs detected in Gold dataset!")
    canonical = _canonical_gold_ids()
    if require_full_gold:
        if set(seen_ids) != canonical:
            missing = sorted(canonical - set(seen_ids))
            extra = sorted(set(seen_ids) - canonical)
            raise RuntimeError(
                f"FATAL: Fail-closed Gold-100 guard failed (found {len(seen_ids)} clips; "
                f"missing={missing[:5]} ({len(missing)} total), extra={extra[:5]})."
            )

    meta["clip_count"] = len(items)
    meta["is_complete_gold_100"] = set(seen_ids) == canonical
    meta["speakers"] = dict(sorted(_count_field(items, "speaker_id").items()))
    meta["intents"] = dict(sorted(_count_field(items, "intent").items()))
    meta["difficulties"] = dict(sorted(_count_field(items, "difficulty").items()))
    meta["total_audio_sec"] = round(sum(len(w) / float(sr) for w, sr in waveforms), 2)
    return items, waveforms, meta


def _count_field(items: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for it in items:
        counts[str(it.get(key, "unknown"))] += 1
    return dict(counts)


def verify_zero_gold_leakage_full(
    gold_items: Sequence[Dict[str, Any]],
    train_records: Sequence[Dict[str, Any]],
    synth_test_records: Optional[Sequence[Dict[str, Any]]] = None,
    extra_texts: Optional[Sequence[str]] = None,
    min_train_rows: int = 1,
    min_synth_test_rows: int = 0,
) -> Dict[str, Any]:
    """
    Fail-closed leakage check across train.jsonl, synth_test.jsonl, RL casual greetings,
    and few-shot reference prompts (Codex M4 / Claude m7).
    """
    if len(train_records) < min_train_rows:
        raise RuntimeError(f"FATAL: train_records has {len(train_records)} rows (< required {min_train_rows}).")
    if synth_test_records is not None and len(synth_test_records) < min_synth_test_rows:
        raise RuntimeError(
            f"FATAL: synth_test_records has {len(synth_test_records)} rows (< required {min_synth_test_rows})."
        )

    guard = GoldLeakageGuard([it["clean_text"] for it in gold_items])
    hits: List[str] = []

    def _scan_records(recs: Sequence[Dict[str, Any]], tag: str) -> int:
        checked = 0
        for rec in recs:
            for fld in ("clean_text", "noisy_asr"):
                txt = str(rec.get(fld) or "").strip()
                if not txt:
                    continue
                checked += 1
                if guard.check(txt)[0]:
                    hits.append(f"{tag}:{rec.get('id', '?')}:{fld}")
        return checked

    n_train_fields = _scan_records(train_records, "train")
    if n_train_fields == 0:
        raise RuntimeError("FATAL: Zero non-empty clean_text/noisy_asr fields audited in train_records!")
    n_test_fields = _scan_records(synth_test_records or [], "synth_test")

    n_extra = 0
    for idx, txt in enumerate(extra_texts or []):
        t = str(txt or "").strip()
        if not t:
            continue
        n_extra += 1
        if guard.check(t)[0]:
            hits.append(f"extra:{idx}")

    if hits:
        raise RuntimeError(f"FATAL: Detected {len(hits)} Gold-100 overlap hit(s): {hits[:5]}")
    return {
        "checked_gold_rows": len(gold_items),
        "checked_train_rows": len(train_records),
        "checked_train_text_fields": n_train_fields,
        "checked_synth_test_rows": len(synth_test_records or []),
        "checked_synth_test_text_fields": n_test_fields,
        "checked_extra_prompts": n_extra,
        "leakage_hits": 0,
    }


# ---- Layer 1: Stratified ASR Evaluation & Whisper Runner ----


def evaluate_asr_stratified(
    gold_items: Sequence[Dict[str, Any]],
    hyps: Sequence[str],
    latencies_ms: Optional[Sequence[float]] = None,
    durations_sec: Optional[Sequence[float]] = None,
    truncated_flags: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Compute micro-averaged WER, CER, SFR, DEER overall + by speaker, intent, and difficulty."""
    if len(gold_items) != len(hyps):
        raise ValueError(f"ASR eval length mismatch: {len(gold_items)} != {len(hyps)}")
    refs = [it["clean_text"] for it in gold_items]
    ents = [it.get("domain_entities") or [] for it in gold_items]
    overall = evaluate_asr(refs, list(hyps), ents)
    if truncated_flags is not None:
        overall["truncated_count"] = sum(1 for f in truncated_flags if f)

    def _slice_by(field: str) -> Dict[str, Any]:
        groups: Dict[str, List[int]] = defaultdict(list)
        for i, it in enumerate(gold_items):
            groups[str(it.get(field, "unknown"))].append(i)
        res = {}
        for k, idxs in sorted(groups.items()):
            sub = evaluate_asr(
                [refs[i] for i in idxs],
                [hyps[i] for i in idxs],
                [ents[i] for i in idxs],
            )
            sub["count"] = len(idxs)
            res[k] = sub
        return res

    out: Dict[str, Any] = {
        "count": len(gold_items),
        "overall": overall,
        "by_speaker": _slice_by("speaker_id"),
        "by_intent": _slice_by("intent"),
        "by_difficulty": _slice_by("difficulty"),
    }
    if latencies_ms and durations_sec and len(latencies_ms) == len(gold_items):
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        dur_arr = np.asarray(durations_sec, dtype=np.float64)
        per_clip_rtf = (lat_arr / 1000.0) / np.maximum(1e-6, dur_arr)
        out["latency"] = {
            "median_ms": round(float(np.median(lat_arr)), 2),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "mean_ms": round(float(np.mean(lat_arr)), 2),
            "total_audio_sec": round(float(dur_arr.sum()), 2),
            "aggregate_rtf": round(float((lat_arr.sum() / 1000.0) / max(1e-6, dur_arr.sum())), 4),
            "median_clip_rtf": round(float(np.median(per_clip_rtf)), 4),
        }
    return out


def transcribe_gold_with_whisper(
    model_path_or_id: str,
    waveforms: Sequence[Tuple[np.ndarray, int]],
    device: str,
    dtype_torch: torch.dtype,
    max_new_tokens: int = 224,
) -> Tuple[List[str], List[float], List[float], List[bool]]:
    """
    Deterministic `batch_size=1` Whisper transcription matching Phase P1 decoding
    (`language="hi"`, `task="transcribe"`, `max_new_tokens=224`, `clean_up_tokenization_spaces=False`).
    Returns `(hyps, latencies_ms, durations_sec, truncated_flags)`.
    """
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path_or_id)
    try:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path_or_id, dtype=dtype_torch)
    except TypeError:
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path_or_id, torch_dtype=dtype_torch)
    model.to(device)
    model.eval()
    if getattr(model.generation_config, "forced_decoder_ids", None) is not None:
        model.generation_config.forced_decoder_ids = None
    eos_id = getattr(processor.tokenizer, "eos_token_id", None)

    def _infer_one(wav: np.ndarray, sr: int) -> Tuple[str, bool]:
        feats = processor.feature_extractor(wav, sampling_rate=sr, return_tensors="pt").input_features.to(
            device=device, dtype=dtype_torch
        )
        with torch.no_grad():
            pred_ids = model.generate(
                feats,
                language="hi",
                task="transcribe",
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
            )
        seq = pred_ids[0].tolist()
        hit_cap = len(seq) >= max_new_tokens and (eos_id is None or seq[-1] != eos_id)
        txt = processor.tokenizer.batch_decode(
            pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return txt, hit_cap

    if waveforms:
        for _ in range(2):
            _infer_one(waveforms[0][0], waveforms[0][1])
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    hyps: List[str] = []
    latencies_ms: List[float] = []
    durations_sec: List[float] = []
    truncated: List[bool] = []
    for wav, sr in waveforms:
        durations_sec.append(len(wav) / float(sr))
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        hyp, hit_cap = _infer_one(wav, sr)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        hyps.append(hyp)
        truncated.append(hit_cap)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hyps, latencies_ms, durations_sec, truncated


# ---- Layer 2: Dual-Granularity Deterministic SLM Evaluation ----


def _summarize_dual_traces(traces: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(1, len(traces))
    c_bds = [t["breakdown_core"] for t in traces]
    a_bds = [t["breakdown_all_slots"] for t in traces]
    return {
        "count": len(traces),
        "schema_valid_rate": round(sum(1 for b in c_bds if b["schema_valid"]) / n, 4),
        "protocol_complete_rate": round(sum(1 for b in c_bds if b["protocol_complete"]) / n, 4),
        "intent_acc": round(sum(1 for b in c_bds if b["intent_match"]) / n, 4),
        "key_entity_acc": round(sum(1 for b in c_bds if b["key_entities_match"]) / n, 4),
        "slot_f1_core": round(float(np.mean([b["slot_f1"] for b in c_bds])) if c_bds else 0.0, 4),
        "slot_f1_all_normalized": round(float(np.mean([b["slot_f1"] for b in a_bds])) if a_bds else 0.0, 4),
        "slot_exact_core": round(sum(1 for b in c_bds if b["slot_exact"]) / n, 4),
        "slot_exact_all_normalized": round(sum(1 for b in a_bds if b["slot_exact"]) / n, 4),
        "raw_slot_exact_rate": round(sum(1 for t in traces if t.get("raw_slot_exact")) / n, 4),
        "raw_factual_grounding_rate": round(sum(1 for b in c_bds if b.get("raw_factual_grounded")) / n, 4),
        "grounded_task_rate": round(sum(1 for b in c_bds if b["grounded"]) / n, 4),
        "voice_style_pass_rate": round(sum(1 for b in c_bds if b["voice_style_ok"]) / n, 4),
        "task_success_core": round(sum(1 for b in c_bds if b["task_success"]) / n, 4),
        "task_success_all_slots": round(sum(1 for b in a_bds if b["task_success"]) / n, 4),
        "mean_reward_core": round(float(np.mean([b["total_reward"] for b in c_bds])) if c_bds else 0.0, 4),
        "mean_reward_all_slots": round(float(np.mean([b["total_reward"] for b in a_bds])) if a_bds else 0.0, 4),
        "oos_clarify_flips": sum(1 for b in c_bds if b["oos_clarify_flip"]),
    }


def evaluate_slm_arm_on_records(
    records: Sequence[Dict[str, Any]],
    input_field: str,
    generate_fn: Callable[..., List[str]],
    batch_size: int = 32,
    train_call_keys: Optional[Set[str]] = None,
    system_prompt: str = TWO_STEP_SYSTEM_PROMPT,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Deterministic two-step evaluation enforcing strict output cardinality (`len(outs) == len(chunk)`),
    canonical `format_tool_call_tag(tc)` Turn-2 feedback (exact parity with `eval_sft.py` — Claude m3),
    and dual `functional_core` + `all_slots_normalized` + `raw_slot_exact` scoring.
    """
    rec_ids = [r["id"] for r in records]
    if len(set(rec_ids)) != len(rec_ids):
        raise ValueError("Duplicate record IDs passed to evaluate_slm_arm_on_records!")

    traces: List[Dict[str, Any]] = []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        t1_msgs = [
            [
                {"role": "system", "content": str(rec.get("system_prompt") or system_prompt)},
                {"role": "user", "content": str(rec[input_field])},
            ]
            for rec in chunk
        ]
        t1_outs = generate_fn(t1_msgs, max_new_tokens=TURN1_MAX_NEW_TOKENS)
        if len(t1_outs) != len(chunk):
            raise RuntimeError(f"FATAL: Turn-1 generator returned {len(t1_outs)} outputs for {len(chunk)} prompts!")

        t2_indices: List[int] = []
        t2_msgs: List[List[Dict[str, str]]] = []
        actual_results: List[Optional[Dict[str, Any]]] = [None] * len(chunk)
        parsed_tcs: List[Optional[Dict[str, Any]]] = [None] * len(chunk)
        for i, (rec, raw_t1) in enumerate(zip(chunk, t1_outs)):
            tc, err = parse_tool_call_tag(raw_t1)
            if tc is not None and err is None:
                parsed_tcs[i] = tc
                if str(tc["intent"]).strip() in ACTION_INTENTS:
                    tr = execute_tool_call(tc)
                    actual_results[i] = tr
                    if tr.get("status") not in ("missing_slot", "invalid"):
                        t2_indices.append(i)
                        t2_msgs.append(
                            [
                                {"role": "system", "content": str(rec.get("system_prompt") or system_prompt)},
                                {"role": "user", "content": str(rec[input_field])},
                                {"role": "assistant", "content": format_tool_call_tag(tc)},
                                {"role": "user", "content": format_tool_result(tr)},
                            ]
                        )

        t2_map: Dict[int, str] = {}
        if t2_msgs:
            t2_outs = generate_fn(t2_msgs, max_new_tokens=TURN2_MAX_NEW_TOKENS)
            if len(t2_outs) != len(t2_msgs):
                raise RuntimeError(f"FATAL: Turn-2 generator returned {len(t2_outs)} outputs for {len(t2_msgs)} prompts!")
            for idx_pos, raw_t2 in zip(t2_indices, t2_outs):
                t2_map[idx_pos] = raw_t2

        for i, (rec, raw_t1) in enumerate(zip(chunk, t1_outs)):
            raw_t2 = t2_map.get(i, "")
            user_txt = str(rec[input_field])
            bd_core = score_rollout(
                raw_turn1=raw_t1,
                raw_turn2=raw_t2,
                gold_tool_call=rec["tool_call"],
                user_text=user_txt,
                actual_tool_result=actual_results[i],
                core_slots_only=True,
            )
            bd_all = score_rollout(
                raw_turn1=raw_t1,
                raw_turn2=raw_t2,
                gold_tool_call=rec["tool_call"],
                user_text=user_txt,
                actual_tool_result=actual_results[i],
                core_slots_only=False,
            )
            raw_slot_exact = bool(parsed_tcs[i] is not None and parsed_tcs[i] == rec["tool_call"])
            call_key = json.dumps(normalize_tool_call_for_eval(rec["tool_call"], core_only=True), sort_keys=True)
            is_novel = bool(train_call_keys is not None and call_key not in train_call_keys)
            traces.append(
                {
                    "id": rec["id"],
                    "speaker_id": rec.get("speaker_id", "unknown"),
                    "intent": rec["tool_call"]["intent"],
                    "difficulty": rec.get("difficulty", "unknown"),
                    "input_field": input_field,
                    "ref_text": rec.get("clean_text", ""),
                    "input_text": user_txt,
                    "gold_tool_call": rec["tool_call"],
                    "pred_turn1": raw_t1,
                    "actual_tool_result": actual_results[i],
                    "pred_turn2": raw_t2,
                    "raw_slot_exact": raw_slot_exact,
                    "is_novel_core_call": is_novel,
                    "breakdown_core": bd_core.to_dict(),
                    "breakdown_all_slots": bd_all.to_dict(),
                }
            )

    def _group_summary(field: str) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for tr in traces:
            groups[str(tr.get(field, "unknown"))].append(tr)
        return {k: _summarize_dual_traces(v) for k, v in sorted(groups.items())}

    summary: Dict[str, Any] = {
        "input_field": input_field,
        "overall": _summarize_dual_traces(traces),
        "by_intent": _group_summary("intent"),
        "by_difficulty": _group_summary("difficulty"),
        "by_speaker": _group_summary("speaker_id"),
    }
    if train_call_keys is not None:
        novel_tr = [t for t in traces if t["is_novel_core_call"]]
        rep_tr = [t for t in traces if not t["is_novel_core_call"]]
        summary["novelty_breakdown"] = {
            "novel_calls": _summarize_dual_traces(novel_tr),
            "repeated_calls": _summarize_dual_traces(rep_tr),
        }
    return summary, traces


# ---- Layer 3: Stratified Sequential Serving Latency & Merged-LoRA Quality Parity ----


def select_stratified_latency_sample(
    records: Sequence[Dict[str, Any]],
    max_samples: int = 24,
) -> List[Dict[str, Any]]:
    """Deterministic round-robin stratified sample across all intents (fixes single-intent bias — M6/M12)."""
    by_intent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_intent[str(rec.get("intent", "unknown"))].append(rec)
    intents = sorted(by_intent.keys())
    cursors = {k: 0 for k in intents}
    picked: List[Dict[str, Any]] = []
    while len(picked) < min(max_samples, len(records)):
        progressed = False
        for k in intents:
            if len(picked) >= max_samples:
                break
            c = cursors[k]
            if c < len(by_intent[k]):
                picked.append(by_intent[k][c])
                cursors[k] = c + 1
                progressed = True
        if not progressed:
            break
    return picked


def _generate_one_timed_exact_tokens(
    model: Any,
    tokenizer: Any,
    policy: Any,
    msgs: Sequence[Dict[str, str]],
    device: str,
    max_new_tokens: int,
    stop_ids: Optional[List[int]],
) -> Tuple[str, float, int]:
    """Single-query greedy generation returning `(text, elapsed_ms, exact_generated_token_count)`."""
    prompt_str = render_chat(tokenizer, msgs, add_generation_prompt=True, policy=policy)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else getattr(tokenizer, "eos_token_id", 0)
    gen_kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        "pad_token_id": pad_id,
    }
    if stop_ids:
        gen_kwargs["eos_token_id"] = stop_ids if len(stop_ids) > 1 else stop_ids[0]

    model.eval()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(**gen_kwargs)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    gen_ids = out_ids[0, len(prompt_ids) :].tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, elapsed_ms, len(gen_ids)


def profile_slm_serving_latency(
    model: Any,
    tokenizer: Any,
    policy: Any,
    sample_records: Sequence[Dict[str, Any]],
    input_field: str,
    device: str,
    stop_ids: Optional[List[int]],
    asr_ms_by_id: Optional[Dict[str, float]] = None,
    max_samples: int = 24,
) -> Dict[str, Any]:
    """
    Stratified sequential `batch_size=1` serving profile measuring actual generated tokens,
    separate 1-turn vs 2-turn latencies, and paired per-clip end-to-end (`asr_ms[i] + slm_ms[i]`)!
    """
    subset = select_stratified_latency_sample(sample_records, max_samples=max_samples)
    if not subset:
        return {"count": 0}

    def _run_one(rec: Dict[str, Any]) -> Tuple[float, Optional[float], int]:
        base_msgs = [
            {"role": "system", "content": TWO_STEP_SYSTEM_PROMPT},
            {"role": "user", "content": str(rec[input_field])},
        ]
        raw_t1, t1_ms, n_tok1 = _generate_one_timed_exact_tokens(
            model, tokenizer, policy, base_msgs, device, TURN1_MAX_NEW_TOKENS, stop_ids
        )
        tc, err = parse_tool_call_tag(raw_t1)
        if tc is not None and err is None and str(tc["intent"]).strip() in ACTION_INTENTS:
            tr = execute_tool_call(tc)
            if tr.get("status") not in ("missing_slot", "invalid"):
                t2_msgs = [
                    *base_msgs,
                    {"role": "assistant", "content": format_tool_call_tag(tc)},
                    {"role": "user", "content": format_tool_result(tr)},
                ]
                _, t2_ms, n_tok2 = _generate_one_timed_exact_tokens(
                    model, tokenizer, policy, t2_msgs, device, TURN2_MAX_NEW_TOKENS, stop_ids
                )
                return t1_ms, t2_ms, n_tok1 + n_tok2
        return t1_ms, None, n_tok1

    for rec in subset[:2]:
        _run_one(rec)

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t1_list: List[float] = []
    t2_active_list: List[float] = []
    tot_slm_list: List[float] = []
    e2e_paired_list: List[float] = []
    tok_list: List[int] = []

    for rec in subset:
        t1_ms, t2_ms, n_toks = _run_one(rec)
        t1_list.append(t1_ms)
        slm_ms = t1_ms + (t2_ms or 0.0)
        if t2_ms is not None:
            t2_active_list.append(t2_ms)
        tot_slm_list.append(slm_ms)
        tok_list.append(n_toks)
        if asr_ms_by_id and rec["id"] in asr_ms_by_id:
            e2e_paired_list.append(asr_ms_by_id[rec["id"]] + slm_ms)

    total_sec = sum(tot_slm_list) / 1000.0
    out: Dict[str, Any] = {
        "count": len(subset),
        "intents_sampled": dict(sorted(_count_field(subset, "intent").items())),
        "turn1_median_ms": round(float(np.median(t1_list)), 1),
        "turn2_active_count": len(t2_active_list),
        "turn2_active_median_ms": round(float(np.median(t2_active_list)), 1) if t2_active_list else None,
        "total_slm_median_ms": round(float(np.median(tot_slm_list)), 1),
        "total_slm_p95_ms": round(float(np.percentile(tot_slm_list, 95)), 1),
        "tokens_per_sec": round(sum(tok_list) / max(1e-6, total_sec), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.startswith("cuda") else 0.0,
    }
    if e2e_paired_list:
        out["paired_e2e_excl_tts_median_ms"] = round(float(np.median(e2e_paired_list)), 1)
        out["paired_e2e_excl_tts_p95_ms"] = round(float(np.percentile(e2e_paired_list, 95)), 1)
    return out


def _load_gemma_arm(
    base_model_id: str,
    adapter_path: Optional[str],
    device: str,
    dtype_torch: torch.dtype,
    merge_adapter: bool = False,
) -> Tuple[Any, Any, Any, Optional[List[int]]]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_src = adapter_path or base_model_id
    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
    except (OSError, FileNotFoundError):
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    policy = resolve_chat_template_policy(tokenizer)
    stop_ids = _resolve_stop_ids(tokenizer)

    try:
        model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype_torch)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype_torch)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        if merge_adapter:
            model = model.merge_and_unload()
    model.to(device)
    model.eval()
    return model, tokenizer, policy, stop_ids


def _git_head_sha() -> Optional[str]:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


# ---- Publication-Ready Markdown Report ----


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if (0.0 < p < 1e-4) else f"{p:.4f}"


def generate_markdown_report(summary: Dict[str, Any]) -> str:
    is_full = bool(summary["gold_meta"].get("is_complete_gold_100", False))
    title = (
        "# Phase P4a — 3-Layer Evaluation Report (Gold-100 & Synthetic Test)"
        if is_full
        else "# [PREVIEW — PARTIAL GOLD, NOT FINAL] Phase P4a 3-Layer Evaluation Report"
    )
    lines: List[str] = [
        title,
        "",
        f"- **Gold clips evaluated:** `{summary['gold_meta']['clip_count']}` (complete_gold_100=`{is_full}`, `{summary['gold_meta']['total_audio_sec']}s` total; speakers: `{summary['gold_meta']['speakers']}`)",
        f"- **Leakage audit:** `{summary['leakage_audit']}`",
        "- **Statistical note:** Item-level paired bootstrap CIs are conditional on the recorded Gold speakers (not generalized across unseen speaker populations); prespecified primary test is `noisy_sft` vs `clean_sft` on `gold_p1_asr` `task_success_core`, with Holm-Bonferroni adjustment on secondary tests.",
        "",
        "## Layer 1 — ASR Diagnostics on Untouched Gold-100 Real Human Audio",
        "",
        "| ASR Model | WER | CER | SFR | DEER | Truncated | Median Latency | Aggregate RTF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for asr_k, label in (
        ("zeroshot_whisper", "Zero-shot Whisper-v3-turbo (Raw)"),
        ("p1_whisper", "Phase P1 Fine-Tuned Whisper (Raw)"),
        ("zeroshot_whisper_rms18", "Zero-shot Whisper-v3-turbo (Peak-Limited -18 dBFS RMS)"),
        ("p1_whisper_rms18", "Phase P1 Fine-Tuned Whisper (Peak-Limited -18 dBFS RMS)"),
    ):
        if asr_k not in summary.get("layer1_asr", {}):
            continue
        ov = summary["layer1_asr"][asr_k]["overall"]
        lat = summary["layer1_asr"][asr_k].get("latency", {})
        lines.append(
            f"| **{label}** | `{ov['wer']:.4f}` | `{ov['cer']:.4f}` | `{ov['sfr']:.4f}` | "
            f"`{ov.get('entity_error_rate', 0.0):.4f}` | `{ov.get('truncated_count', 0)}` | "
            f"`{lat.get('median_ms', 0.0):.1f} ms` | `{lat.get('aggregate_rtf', 0.0):.4f}` |"
        )

    lines.extend([
        "",
        "## Layer 2 — SLM & Agent Robustness on Real Human Gold-100 (P1 Whisper Audio)",
        "",
        "| Arm | Gold Clean Task (Core / All-Norm) | Gold P1-ASR Task (Core / All-Norm) | ASR Drop (Core) | Gold P1-ASR Slot F1 (Core / All) | Raw Factual Grounding | Grounded Task | Gold ZS-ASR Task (Core) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm_name, arm_d in summary.get("layer2_slm", {}).items():
        gc_ov = arm_d["gold_clean"]["overall"]
        gp_ov = arm_d["gold_p1_asr"]["overall"]
        gz_ov = arm_d["gold_zeroshot_asr"]["overall"]
        drop = gp_ov["task_success_core"] - gc_ov["task_success_core"]
        lines.append(
            f"| **{arm_name}** | `{gc_ov['task_success_core']:.3f}` / `{gc_ov['task_success_all_slots']:.3f}` | "
            f"`{gp_ov['task_success_core']:.3f}` / `{gp_ov['task_success_all_slots']:.3f}` | `{drop:+.3f}` | "
            f"`{gp_ov['slot_f1_core']:.3f}` / `{gp_ov['slot_f1_all_normalized']:.3f}` | "
            f"`{gp_ov['raw_factual_grounding_rate']:.3f}` | `{gp_ov['grounded_task_rate']:.3f}` | "
            f"`{gz_ov['task_success_core']:.3f}` |"
        )

    if summary.get("head_to_head_gold_p1_asr"):
        lines.extend([
            "",
            "### Statistical Significance on Gold-100 (`gold_p1_asr`, Paired Bootstrap 95% CI + Exact McNemar)",
            "",
            "| Comparison | Primary? | Core Task $\\Delta$ (95% CI) | McNemar p (Holm adj, b/c) | Core Slot F1 $\\Delta$ (95% CI) |",
            "|---|---|---:|---:|---:|",
        ])
        for comp_name, cd in summary["head_to_head_gold_p1_asr"].items():
            tc = cd["task_success_core"]
            mc = tc["mcnemar"]
            sf = cd["slot_f1_core"]
            lines.append(
                f"| `{comp_name}` | `{'YES' if cd.get('is_prespecified_primary') else 'no'}` | "
                f"`{tc['delta']:+.4f}` (`[{tc['ci_low']:+.4f}, {tc['ci_high']:+.4f}]`) | "
                f"`{_fmt_p(mc['p_value'])}` (Holm `{_fmt_p(mc.get('p_value_holm', mc['p_value']))}`, `{mc['b_only_wins']}/{mc['a_only_wins']}`) | "
                f"`{sf['delta']:+.4f}` (`[{sf['ci_low']:+.4f}, {sf['ci_high']:+.4f}]`) |"
            )

    if summary.get("layer3_systems"):
        lines.extend([
            "",
            "## Layer 3 — Systems & Serving Latency (`batch_size=1`, Stratified Gold-100)",
            "",
            "| Profile | Turn-1 Median | Turn-2 Active Median | Total SLM Median (p95) | Paired E2E Excl. TTS (p95) | Tokens/sec | Peak VRAM |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for prof_name, pd in summary["layer3_systems"].items():
            if not isinstance(pd, dict) or "total_slm_median_ms" not in pd:
                continue
            e2e_s = (
                f"`{pd['paired_e2e_excl_tts_median_ms']} ms` (`{pd['paired_e2e_excl_tts_p95_ms']} ms`)"
                if "paired_e2e_excl_tts_median_ms" in pd
                else "`n/a`"
            )
            lines.append(
                f"| `{prof_name}` | `{pd['turn1_median_ms']} ms` | `{pd.get('turn2_active_median_ms')} ms` | "
                f"`{pd['total_slm_median_ms']} ms` (`{pd['total_slm_p95_ms']} ms`) | {e2e_s} | "
                f"`{pd['tokens_per_sec']}` | `{pd['peak_vram_gb']} GB` |"
            )
    return "\n".join(lines) + "\n"


# ---- CLI & Main Orchestrator ----


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase P4a — 3-Layer Evaluation Suite on Gold-100 & Synth Test.")
    p.add_argument("--mode", type=str, default="full_bf16", choices=["full_bf16", "dryrun"])
    p.add_argument("--gold-repo", type=str, default="Ved-iitm/marwari-farmer-voice-eval-100")
    p.add_argument("--gold-revision", type=str, default="")
    p.add_argument("--gold-local-jsonl", type=str, default="")
    p.add_argument("--allow-partial-gold", action="store_true", help="Preview only (never for final Gold-100 publication).")
    p.add_argument("--train-jsonl", type=str, required=True)
    p.add_argument("--synth-test-jsonl", type=str, required=True)
    p.add_argument("--whisper-base", type=str, default=DEFAULT_WHISPER_BASE)
    p.add_argument("--whisper-p1", type=str, required=True)
    p.add_argument("--base-model", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--clean-sft", type=str, required=True)
    p.add_argument("--noisy-sft", type=str, required=True)
    p.add_argument("--noisy-rl", type=str, required=True)
    p.add_argument("--provenance-json", type=str, default="", help="Optional JSON file with resolved upstream 40-char SHAs.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--counterfactual-n", type=int, default=60)
    p.add_argument("--latency-n", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--output-dir", type=str, required=True)
    return p.parse_args(argv)


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def run_p4_suite(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.dtype == "bfloat16" and device.startswith("cuda") and native_bf16_supported():
        dtype_torch = torch.bfloat16
    else:
        dtype_torch = torch.float32

    train_records = load_jsonl(args.train_jsonl)
    synth_test = load_jsonl(args.synth_test_jsonl)
    train_call_keys_core = {
        json.dumps(normalize_tool_call_for_eval(r["tool_call"], core_only=True), sort_keys=True)
        for r in train_records
        if isinstance(r.get("tool_call"), dict)
    }

    is_full_mode = args.mode == "full_bf16" and not args.allow_partial_gold
    gold_items, waveforms, gold_meta = load_gold_dataset_with_audio(
        gold_repo=args.gold_repo if not args.gold_local_jsonl else None,
        gold_revision=args.gold_revision.strip() or None,
        gold_local_jsonl=args.gold_local_jsonl.strip() or None,
        require_full_gold=is_full_mode,
    )
    greeting_texts = [t for pair in CASUAL_OOS_GREETINGS for t in pair]
    leakage_audit = verify_zero_gold_leakage_full(
        gold_items=gold_items,
        train_records=train_records,
        synth_test_records=synth_test,
        extra_texts=greeting_texts,
        min_train_rows=4500 if is_full_mode else 1,
        min_synth_test_rows=500 if is_full_mode else 0,
    )
    print(f"[P4a] Loaded Gold dataset ({gold_meta['clip_count']} clips, complete={gold_meta['is_complete_gold_100']}); leakage_hits=0.")

    # ---- Layer 1: ASR Evaluation (Raw AND Peak-Limited -18 dBFS RMS Ablation) ----
    rms_pairs = [rms_normalize_audio(w, target_dbfs=-18.0, peak_limit=0.95) for w, _ in waveforms]
    waveforms_rms18 = [(nw, sr) for (nw, _), (_, sr) in zip(rms_pairs, waveforms)]
    rms_stats_list = [st for _, st in rms_pairs]

    print(f"[P4a][Layer 1] Transcribing {len(gold_items)} Gold clips (Raw) with Zero-shot Whisper ({args.whisper_base})...")
    zs_hyps, zs_lat, durs, zs_trunc = transcribe_gold_with_whisper(args.whisper_base, waveforms, device, dtype_torch)
    zs_asr_eval = evaluate_asr_stratified(gold_items, zs_hyps, zs_lat, durs, zs_trunc)
    print(
        f"  Zero-shot Whisper (Raw)  : WER={zs_asr_eval['overall']['wer']:.4f} | CER={zs_asr_eval['overall']['cer']:.4f} "
        f"| SFR={zs_asr_eval['overall']['sfr']:.4f} | DEER={zs_asr_eval['overall'].get('entity_error_rate', 0.0):.4f}"
    )

    zs_rms_hyps, zs_rms_lat, _, zs_rms_trunc = transcribe_gold_with_whisper(
        args.whisper_base, waveforms_rms18, device, dtype_torch
    )
    zs_rms_asr_eval = evaluate_asr_stratified(gold_items, zs_rms_hyps, zs_rms_lat, durs, zs_rms_trunc)
    print(
        f"  Zero-shot Whisper (RMS18): WER={zs_rms_asr_eval['overall']['wer']:.4f} | CER={zs_rms_asr_eval['overall']['cer']:.4f} "
        f"| DEER={zs_rms_asr_eval['overall'].get('entity_error_rate', 0.0):.4f}"
    )

    print(f"[P4a][Layer 1] Transcribing {len(gold_items)} Gold clips (Raw & RMS18) with Phase P1 Whisper ({args.whisper_p1})...")
    p1_hyps, p1_lat, _, p1_trunc = transcribe_gold_with_whisper(args.whisper_p1, waveforms, device, dtype_torch)
    p1_asr_eval = evaluate_asr_stratified(gold_items, p1_hyps, p1_lat, durs, p1_trunc)
    asr_paired_ci = paired_asr_bootstrap_ci(gold_items, zs_hyps, p1_hyps, seed=args.seed)
    print(
        f"  Phase P1 Whisper (Raw)   : WER={p1_asr_eval['overall']['wer']:.4f} (delta={asr_paired_ci['wer_delta_p1_minus_zs']['delta']:+.4f}) "
        f"| CER={p1_asr_eval['overall']['cer']:.4f} | DEER={p1_asr_eval['overall'].get('entity_error_rate', 0.0):.4f} "
        f"| median={p1_asr_eval['latency']['median_ms']}ms | RTF={p1_asr_eval['latency']['aggregate_rtf']}"
    )

    p1_rms_hyps, p1_rms_lat, _, p1_rms_trunc = transcribe_gold_with_whisper(
        args.whisper_p1, waveforms_rms18, device, dtype_torch
    )
    p1_rms_asr_eval = evaluate_asr_stratified(gold_items, p1_rms_hyps, p1_rms_lat, durs, p1_rms_trunc)
    asr_rms_vs_raw_ci = paired_asr_bootstrap_ci(gold_items, p1_hyps, p1_rms_hyps, seed=args.seed)
    asr_paired_rms_ci = paired_asr_bootstrap_ci(gold_items, zs_rms_hyps, p1_rms_hyps, seed=args.seed)
    print(
        f"  Phase P1 Whisper (RMS18) : WER={p1_rms_asr_eval['overall']['wer']:.4f} (vs raw={asr_rms_vs_raw_ci['wer_delta_p1_minus_zs']['delta']:+.4f}) "
        f"| CER={p1_rms_asr_eval['overall']['cer']:.4f} | DEER={p1_rms_asr_eval['overall'].get('entity_error_rate', 0.0):.4f}"
    )

    asr_rows: List[Dict[str, Any]] = []
    p1_asr_ms_by_id: Dict[str, float] = {}
    for item, z_h, zr_h, p_h, pr_h, z_ms, p_ms, dur, zt, pt, prt, rst in zip(
        gold_items, zs_hyps, zs_rms_hyps, p1_hyps, p1_rms_hyps, zs_lat, p1_lat, durs, zs_trunc, p1_trunc, p1_rms_trunc, rms_stats_list
    ):
        item["zeroshot_asr"] = z_h
        item["zeroshot_asr_rms18"] = zr_h
        item["p1_asr"] = p_h
        item["p1_asr_rms18"] = pr_h
        p1_asr_ms_by_id[item["id"]] = float(p_ms)
        asr_rows.append(
            {
                "id": item["id"],
                "speaker_id": item["speaker_id"],
                "intent": item["intent"],
                "difficulty": item["difficulty"],
                "ref_text": item["clean_text"],
                "zeroshot_whisper_hyp": z_h,
                "zeroshot_whisper_rms18_hyp": zr_h,
                "p1_whisper_hyp": p_h,
                "p1_whisper_rms18_hyp": pr_h,
                "zeroshot_cer": round(evaluate_asr([item["clean_text"]], [z_h])["cer"], 4),
                "p1_cer": round(evaluate_asr([item["clean_text"]], [p_h])["cer"], 4),
                "p1_rms18_cer": round(evaluate_asr([item["clean_text"]], [pr_h])["cer"], 4),
                "zeroshot_truncated": zt,
                "p1_truncated": pt,
                "p1_rms18_truncated": prt,
                "audio_sec": round(dur, 3),
                **rst,
                "zeroshot_ms": round(z_ms, 2),
                "p1_ms": round(p_ms, 2),
                "p1_clip_rtf": round((p_ms / 1000.0) / max(1e-6, dur), 4),
            }
        )
    _write_jsonl(out_dir / "gold_asr_transcripts.jsonl", asr_rows)

    # ---- Layer 2: All 4 Gemma-3-4B Arms on Gold-100 (Raw + RMS18 + Clean + ZS) + Synth Test ----
    arms: List[Tuple[str, Optional[str]]] = [
        ("zero_shot_base", None),
        ("clean_sft", args.clean_sft),
        ("noisy_sft", args.noisy_sft),
        ("noisy_sft_rl", args.noisy_rl),
    ]
    layer2_slm: Dict[str, Any] = {}
    gold_p1_traces_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    gold_p1_rms18_traces_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    gold_zs_traces_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    synth_noisy_traces_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    asr_downstream_gain_by_arm: Dict[str, Any] = {}
    layer3_systems: Dict[str, Any] = {"whisper_p1_asr": p1_asr_eval.get("latency", {})}

    for arm_name, adapter_p in arms:
        print(f"\n[P4a][Layer 2] Loading arm '{arm_name}' (adapter={adapter_p or 'NONE'})...")
        model, tokenizer, policy, stop_ids = _load_gemma_arm(
            args.base_model, adapter_p, device=device, dtype_torch=dtype_torch, merge_adapter=False
        )

        def _gen(batch_msgs: Sequence[Sequence[Dict[str, str]]], max_new_tokens: int = TURN1_MAX_NEW_TOKENS) -> List[str]:
            return generate_batch_greedy(
                model=model,
                tokenizer=tokenizer,
                policy=policy,
                batch_messages=batch_msgs,
                device=device,
                max_new_tokens=max_new_tokens,
                stop_token_ids=stop_ids,
            )

        g_clean, tr_gc = evaluate_slm_arm_on_records(gold_items, "clean_text", _gen, args.batch_size, train_call_keys_core)
        g_p1, tr_gp1 = evaluate_slm_arm_on_records(gold_items, "p1_asr", _gen, args.batch_size, train_call_keys_core)
        g_p1_rms, tr_gp1_rms = evaluate_slm_arm_on_records(
            gold_items, "p1_asr_rms18", _gen, args.batch_size, train_call_keys_core
        )
        g_zs, tr_gzs = evaluate_slm_arm_on_records(gold_items, "zeroshot_asr", _gen, args.batch_size, train_call_keys_core)
        st_clean, _ = evaluate_slm_arm_on_records(synth_test, "clean_text", _gen, args.batch_size, train_call_keys_core)
        st_noisy, tr_stn = evaluate_slm_arm_on_records(synth_test, "noisy_asr", _gen, args.batch_size, train_call_keys_core)
        cf_probe = run_counterfactual_grounding_probe(
            synth_test, _gen, input_field="noisy_asr", max_examples=args.counterfactual_n, batch_size=args.batch_size
        )
        greet_probe = evaluate_casual_greeting_holdout(_gen, batch_size=min(16, args.batch_size))

        gold_p1_traces_by_arm[arm_name] = tr_gp1
        gold_p1_rms18_traces_by_arm[arm_name] = tr_gp1_rms
        gold_zs_traces_by_arm[arm_name] = tr_gzs
        synth_noisy_traces_by_arm[arm_name] = tr_stn

        # Paired ASR-to-ASR downstream gain (`gold_p1_asr` vs `gold_zeroshot_asr` on the same arm — Claude M5!)
        p1_ok = [bool(r["breakdown_core"]["task_success"]) for r in tr_gp1]
        p1_rms_ok = [bool(r["breakdown_core"]["task_success"]) for r in tr_gp1_rms]
        zs_ok = [bool(r["breakdown_core"]["task_success"]) for r in tr_gzs]
        cl_ok = [bool(r["breakdown_core"]["task_success"]) for r in tr_gc]
        asr_downstream_gain_by_arm[arm_name] = {
            "p1_vs_zs_asr_task_core": {
                **paired_bootstrap_ci([float(x) for x in zs_ok], [float(x) for x in p1_ok], seed=args.seed),
                "mcnemar": exact_mcnemar_pvalue(zs_ok, p1_ok),
            },
            "p1_rms18_vs_raw_task_core": {
                **paired_bootstrap_ci([float(x) for x in p1_ok], [float(x) for x in p1_rms_ok], seed=args.seed),
                "mcnemar": exact_mcnemar_pvalue(p1_ok, p1_rms_ok),
            },
            "p1_asr_minus_clean_drop_core": paired_bootstrap_ci(
                [float(x) for x in cl_ok], [float(x) for x in p1_ok], seed=args.seed
            ),
        }

        # Persist ALL prediction traces cleanly for full auditability (Claude m4!)
        _write_jsonl(out_dir / f"gold_p1_predictions_{arm_name}.jsonl", tr_gp1)
        _write_jsonl(out_dir / f"gold_p1_rms18_predictions_{arm_name}.jsonl", tr_gp1_rms)
        _write_jsonl(out_dir / f"gold_clean_predictions_{arm_name}.jsonl", tr_gc)
        _write_jsonl(out_dir / f"gold_zeroshot_predictions_{arm_name}.jsonl", tr_gzs)
        _write_jsonl(out_dir / f"synth_test_noisy_predictions_{arm_name}.jsonl", tr_stn)

        layer2_slm[arm_name] = {
            "adapter": adapter_p,
            "gold_clean": g_clean,
            "gold_p1_asr": g_p1,
            "gold_p1_asr_rms18": g_p1_rms,
            "gold_zeroshot_asr": g_zs,
            "synth_test_clean": st_clean,
            "synth_test_noisy": st_noisy,
            "counterfactual_probe_synth_test": cf_probe,
            "casual_greetings_regression_probe": greet_probe,
        }
        print(
            f"  DONE {arm_name} | gold_clean={g_clean['overall']['task_success_core']:.3f} | "
            f"gold_p1_raw={g_p1['overall']['task_success_core']:.3f} | "
            f"gold_p1_rms18={g_p1_rms['overall']['task_success_core']:.3f} | "
            f"gold_zs_asr={g_zs['overall']['task_success_core']:.3f} | "
            f"synth_test_noisy={st_noisy['overall']['task_success_core']:.3f} | "
            f"cf={cf_probe['followed_rate']:.3f} | greet_probe={greet_probe['intent_acc']:.3f}"
        )

        # ---- Layer 3 Stratified Serving Latency & Merged-LoRA Output Parity Check (Claude M6/M7, Codex M12) ----
        if arm_name == "noisy_sft_rl" and args.latency_n > 0:
            print(f"[P4a][Layer 3] Stratified bs=1 serving latency (unmerged LoRA, n={args.latency_n})...")
            layer3_systems["noisy_sft_rl_unmerged_lora"] = profile_slm_serving_latency(
                model, tokenizer, policy, gold_items, "p1_asr", device, stop_ids, p1_asr_ms_by_id, max_samples=args.latency_n
            )
            if hasattr(model, "merge_and_unload"):
                print(f"[P4a][Layer 3] Merging LoRA weights -> verifying Gold-100 output parity & bs=1 latency...")
                merged_model = model.merge_and_unload()
                merged_model.eval()

                def _gen_merged(batch_msgs: Sequence[Sequence[Dict[str, str]]], max_new_tokens: int = TURN1_MAX_NEW_TOKENS) -> List[str]:
                    return generate_batch_greedy(
                        model=merged_model, tokenizer=tokenizer, policy=policy,
                        batch_messages=batch_msgs, device=device, max_new_tokens=max_new_tokens, stop_token_ids=stop_ids,
                    )

                g_p1_merged, tr_merged = evaluate_slm_arm_on_records(
                    gold_items, "p1_asr", _gen_merged, args.batch_size, train_call_keys_core
                )
                exact_t1 = sum(1 for a, b in zip(tr_gp1, tr_merged) if a["pred_turn1"] == b["pred_turn1"]) / max(1, len(tr_gp1))
                exact_both = sum(
                    1 for a, b in zip(tr_gp1, tr_merged)
                    if a["pred_turn1"] == b["pred_turn1"] and a["pred_turn2"] == b["pred_turn2"]
                ) / max(1, len(tr_gp1))
                layer3_systems["merged_vs_unmerged_parity"] = {
                    "gold_p1_task_core_unmerged": g_p1["overall"]["task_success_core"],
                    "gold_p1_task_core_merged": g_p1_merged["overall"]["task_success_core"],
                    "task_core_delta": round(
                        g_p1_merged["overall"]["task_success_core"] - g_p1["overall"]["task_success_core"], 4
                    ),
                    "exact_turn1_match_rate": round(exact_t1, 4),
                    "exact_both_turns_match_rate": round(exact_both, 4),
                }
                layer3_systems["noisy_sft_rl_merged_bf16"] = profile_slm_serving_latency(
                    merged_model, tokenizer, policy, gold_items, "p1_asr", device, stop_ids, p1_asr_ms_by_id, max_samples=args.latency_n
                )
                del merged_model

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Crash-safe incremental checkpoint after each arm!
        (out_dir / "p4_partial_checkpoint.json").write_text(
            json.dumps({"completed_arms": list(layer2_slm.keys()), "layer2_slm": layer2_slm}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    provenance = {}
    if args.provenance_json and Path(args.provenance_json).exists():
        provenance = json.loads(Path(args.provenance_json).read_text(encoding="utf-8"))
    provenance["git_head_sha"] = _git_head_sha()

    summary = {
        "mode": args.mode,
        "seed": args.seed,
        "elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "provenance": provenance,
        "gold_meta": gold_meta,
        "leakage_audit": leakage_audit,
        "synth_test_count": len(synth_test),
        "layer1_asr": {
            "zeroshot_whisper": zs_asr_eval,
            "zeroshot_whisper_rms18": zs_rms_asr_eval,
            "p1_whisper": p1_asr_eval,
            "p1_whisper_rms18": p1_rms_asr_eval,
            "paired_p1_vs_zeroshot_ci": asr_paired_ci,
            "paired_p1_rms18_vs_raw_ci": asr_rms_vs_raw_ci,
            "paired_p1_vs_zeroshot_rms18_ci": asr_paired_rms_ci,
        },
        "layer2_slm": layer2_slm,
        "asr_downstream_gain_by_arm": asr_downstream_gain_by_arm,
        "head_to_head_gold_p1_asr": build_head_to_head_comparisons(
            gold_p1_traces_by_arm, primary_pair="noisy_sft_vs_clean_sft", seed=args.seed
        ),
        "head_to_head_gold_p1_asr_rms18": build_head_to_head_comparisons(
            gold_p1_rms18_traces_by_arm, primary_pair="", seed=args.seed
        ),
        "head_to_head_gold_zeroshot_asr": build_head_to_head_comparisons(
            gold_zs_traces_by_arm, primary_pair="", seed=args.seed
        ),
        "head_to_head_synth_test_noisy": build_head_to_head_comparisons(
            synth_noisy_traces_by_arm, primary_pair="", seed=args.seed
        ),
        "layer3_systems": layer3_systems,
    }
    (out_dir / "p4_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "phase_p4_report.md").write_text(generate_markdown_report(summary), encoding="utf-8")
    print(f"\n[P4a] Completed in {summary['elapsed_minutes']} min -> {out_dir / 'p4_eval_summary.json'}")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_p4_suite(args)


if __name__ == "__main__":
    main()
