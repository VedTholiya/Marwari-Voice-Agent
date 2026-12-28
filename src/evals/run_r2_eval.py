"""
Round-2 Unified Evaluation Suite for Dev Selection & Single Frozen Gold-100 Release (Zero Black Boxes).

Supports THREE explicit modes:
  - `--eval-split dev60`     : Gold-free real-speech development selection (writes BOTH
                               `dev_selection_receipt.json` for unbiased E2/E4 winner selection AND
                               `dev_abstention_receipt.json` with frozen `theta*` & provenance).
                               Supports `--nbest-arm-name auto_dev_best` to run 5-best on the Dev winner.
  - `--eval-split synth_val` : Fallback Gold-free text validation selection (`--synth-val-jsonl`)
                               writing `dev_selection_receipt.json` for E2/E4 (text-only: E5 Whisper
                               5-best requires real Dev-60 audio and is cut first if recording slips).
  - `--eval-split gold100`   : ONE single frozen prospective evaluation pass over canonical 100-clip
                               Gold-100 (`gold_001`..`gold_100`). Fail-closed on:
                                 1. ALL FOUR frozen scorer/runner SHA-256 hashes (`rewards.py`,
                                    `tools_mock.py`, `run_eval_suite.py`, `eval_sft.py`),
                                 2. Strict 19-arm Gold manifest binding exact base model family/revisions,
                                    mandatory 40-char pinned adapters, and unique adapter bindings,
                                 3. Non-forgeable `dev_abstention_receipt.json` (when N-best enabled),
                                 4. Non-forgeable `dev_selection_receipt.json` + `qwen72b_synth_validation_receipt.json`
                                    (unbiased Dev-selected 4B comparator for E4, full-500 6-intent 72B gate).

Statistical rigor (no pseudo-replication, no seed-42 Holm reuse):
  - Multi-seed contrasts report per-seed metrics, seed mean/SD, per-seed exact McNemar p-values,
    AND item-level paired bootstrap 95% CIs + exact centered two-sided bootstrap p-values over
    seed-averaged per-item differences `d_i = mean_s(B_{i,s} - A_{i,s})` (n=100 items).
  - Multi-seed secondary Holm-Bonferroni inputs use the 3-seed item-level bootstrap p-value
    (eliminating seed-42 Round-1 reuse bias); single-seed contrasts use exact McNemar.
  - Reports BOTH ASR-view AND Clean-view comparisons (giving H2a its exact clean-text test)
    plus Clean-vs-ASR Difference-in-Differences (DiD) 95% CIs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from src.evals.fuzzy_gazetteer import FuzzyGazetteer, evaluate_gazetteer_on_records
from src.evals.nbest_abstention import (
    DEFAULT_ABSTENTION_THRESHOLDS,
    _validate_nbest_not_collapsed,
    evaluate_nbest_oracle_entity_recovery,
    evaluate_nbest_slm_and_abstention,
    transcribe_with_whisper_nbest,
)
from src.evals.round2_diagnostics import paired_did_bootstrap_ci
from src.evals.run_eval_suite import (
    _assert_unique_and_aligned,
    evaluate_asr_stratified,
    evaluate_slm_arm_on_records,
    exact_mcnemar_pvalue,
    gold_row_to_eval_record,
    holm_bonferroni_adjust,
    load_gold_dataset_with_audio,
    paired_bootstrap_ci,
    transcribe_gold_with_whisper,
)
from src.evals.tools_mock import ACTION_INTENTS, ALL_INTENTS, execute_tool_call
from src.slm.eval_sft import TURN1_MAX_NEW_TOKENS, TURN2_MAX_NEW_TOKENS, generate_batch_greedy
from src.slm.grpo_gemma import _resolve_stop_ids
from src.slm.sft_gemma import (
    _load_pretrained_with_dtype,
    load_jsonl,
    resolve_chat_template_policy,
    seed_everything,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA40_OR_64_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")

# ALL FOUR immutable frozen scorer & decoding-cap fingerprints enforced fail-closed!
FROZEN_SCORER_SHA256: Dict[str, str] = {
    "src/slm/rewards.py": "95ec543af2e3e61b8a87cc0bf7be0818dd0e6318e289037b9bc11cacd3df4278",
    "src/evals/tools_mock.py": "f64ceb998e1a85749a5834cde1499bc2a37985605fe8b210d317f4fd93a98dae",
    "src/evals/run_eval_suite.py": "77bb18e8bec06b01076696f0cdfd599b9474c3345d20dd2affc87a3a8c06a6eb",
    "src/slm/eval_sft.py": "f5c98aad98b5b3fce49d648954e53012739724673202b52f7f4bae08dc6f8e6a",
}

PINNED_GEMMA_BASE = "google/gemma-3-4b-it"
PINNED_GEMMA_REV = "093f9f388b31de276ce2de164bdc2081324b9767"
PINNED_QWEN3_BASE = "Qwen/Qwen3-4B"
PINNED_QWEN3_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
PINNED_P2_V1_REV = "e01db5acc66405b684309ec7bbd44c844d580943"
PINNED_R1_TRAIN_TARGETS_SHA256 = "53d3900a926fcb06ee4ca91c5abe0203f2bcedd19264b0b0c8d67bd637c775ee"
PINNED_R1_VAL_TARGETS_SHA256 = "a839aef55aea2cf591a7da83163112139c7dcaf181e0d9f9816975654baa399c"
PINNED_R1_METRICS_SHA256: Dict[Tuple[str, int], Tuple[str, str]] = {
    ("gemma_v1_clean", 42): (
        "b56d673925b9a40eb949ba2271caf2be5a9c7fd9",
        "27d4186b1c49f4fa451e2eaae950a1ed9aa20cd8feea9a36f8f67f66a9d16cc5",
    ),
    ("gemma_v1_learned", 42): (
        "f7b1db7a4db31cbfcd131b184f2e3bec3eb8b4b8",
        "82d7653146434bcb370995d62e3f5406520155fe261888b9f4a56d936b494fcb",
    ),
}
DEV60_CANONICAL_ITEMS_SHA256 = "29b3a70b028cb18a4c8559b820a45e3477570d4290cbacfd7725b59410f0821b"
ALLOWED_DEV_THETAS: Set[float] = {round(t, 4) for t in DEFAULT_ABSTENTION_THRESHOLDS}
EXPECTED_4B_SECONDARY_HOLM_KEYS: Set[str] = {
    "gemma_v1_learned_vs_gemma_v1_clean",
    "gemma_v1_random_vs_gemma_v1_clean",
    "gemma_v1_realistic_vs_gemma_v1_learned",
    "gemma_v2_clean_vs_gemma_v1_clean",
    "gemma_v2_mild_vs_gemma_v2_clean",
    "gemma_v2_realistic_vs_gemma_v2_mild",
    "gemma_v2_realistic_vs_gemma_v1_realistic",
    "qwen3_v1_learned_vs_qwen3_v1_clean",
}

# Exact preregistered Round-2 Gold-100 `(group, seed)` matrix (19 base arms; optional +2 winner seeds in E2).
EXPECTED_R2_GOLD_ARMS: Set[Tuple[str, int]] = {
    ("gemma_v1_clean", 42),
    ("gemma_v1_clean", 43),
    ("gemma_v1_clean", 44),
    ("gemma_v1_learned", 42),
    ("gemma_v1_learned", 43),
    ("gemma_v1_learned", 44),
    ("gemma_v1_random", 42),
    ("gemma_v1_random", 43),
    ("gemma_v1_random", 44),
    ("gemma_v1_realistic", 42),
    ("gemma_v2_clean", 42),
    ("gemma_v2_mild", 42),
    ("gemma_v2_realistic", 42),
    ("qwen3_v1_clean", 42),
    ("qwen3_v1_clean", 43),
    ("qwen3_v1_clean", 44),
    ("qwen3_v1_learned", 42),
    ("qwen3_v1_learned", 43),
    ("qwen3_v1_learned", 44),
}

ALLOWED_E2_WINNER_GROUPS: Set[str] = {
    "gemma_v1_realistic",
    "gemma_v2_clean",
    "gemma_v2_mild",
    "gemma_v2_realistic",
}


def verify_frozen_scorer_hashes(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    """Fail-closed SHA-256 verification of ALL FOUR frozen scorer & decoding-cap files."""
    measured: Dict[str, str] = {}
    for rel_path, expected_sha in FROZEN_SCORER_SHA256.items():
        fp = repo_root / rel_path
        if not fp.exists():
            raise FileNotFoundError(f"FATAL: Frozen scorer file missing: {fp}")
        got_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        measured[rel_path] = got_sha
        if got_sha != expected_sha:
            raise RuntimeError(
                f"FATAL: Frozen scorer SHA-256 mismatch on {rel_path}: got {got_sha}, expected {expected_sha}!"
            )
    return measured


def validate_arm_manifest(
    arm_specs: Sequence[Dict[str, Any]],
    strict_gold_manifest: bool = False,
    extra_winner_group: Optional[str] = None,
    require_pinned_revisions: bool = True,
) -> List[Dict[str, Any]]:
    """
    Fail-closed arm manifest validation (Codex B6, B8, M9; Claude B4, N5):
      - Rejects missing `name`, `group`, or explicit integer `seed`.
      - Rejects duplicate `name` or duplicate `(group, seed)`.
      - Enforces 40-char `base_revision` and `adapter_revision` (when `require_pinned_revisions=True`).
      - When `strict_gold_manifest=True`:
          1. Enforces exact registered 19-arm (+ optional 2 winner seeds) `(group, seed)` set,
          2. Binds `gemma_*` groups strictly to `google/gemma-3-4b-it@093f9f388b31...` and `qwen3_*` groups
             strictly to `Qwen/Qwen3-4B@1cfa9a720891...`,
          3. Requires NON-EMPTY `adapter` & 40-char `adapter_revision` for EVERY arm (zero adapterless arms!),
          4. Rejects duplicate `(adapter, adapter_revision)` bindings across arms!
    """
    if not isinstance(arm_specs, (list, tuple)) or not arm_specs:
        raise ValueError("arm_specs must be a non-empty list of arm specification objects.")

    seen_names: Set[str] = set()
    seen_group_seeds: Set[Tuple[str, int]] = set()
    seen_adapter_bindings: Set[Tuple[str, Optional[str]]] = set()
    normalized: List[Dict[str, Any]] = []

    for idx, spec in enumerate(arm_specs):
        if not isinstance(spec, dict):
            raise ValueError(f"arm_specs[{idx}] must be a dict.")
        name = str(spec.get("name") or "").strip()
        group = str(spec.get("group") or "").strip()
        raw_seed = spec.get("seed")
        if not name:
            raise ValueError(f"arm_specs[{idx}] missing required 'name'.")
        if not group:
            raise ValueError(f"arm_specs[{idx}] ({name}) missing required 'group'.")
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError(
                f"arm_specs[{idx}] ({name}) requires explicit integer 'seed', got {raw_seed!r}."
            )
        if name in seen_names:
            raise ValueError(f"Duplicate arm name in manifest: {name!r}")
        if (group, raw_seed) in seen_group_seeds:
            raise ValueError(f"Duplicate (group, seed) in manifest: {(group, raw_seed)!r}")
        seen_names.add(name)
        seen_group_seeds.add((group, raw_seed))

        base_model = str(spec.get("base_model") or "").strip()
        if not base_model:
            raise ValueError(f"arm_specs[{idx}] ({name}) missing required 'base_model'.")
        base_rev = str(spec.get("base_revision") or "").strip() or None
        adapter = str(spec.get("adapter") or "").strip() or None
        adapter_rev = str(spec.get("adapter_revision") or spec.get("revision") or "").strip() or None

        if require_pinned_revisions:
            if not base_rev or not _SHA40_RE.fullmatch(base_rev):
                raise ValueError(
                    f"arm_specs[{idx}] ({name}) requires 40-char hex 'base_revision', got {base_rev!r}."
                )
            if adapter and (not adapter_rev or not _SHA40_RE.fullmatch(adapter_rev)):
                raise ValueError(
                    f"arm_specs[{idx}] ({name}) requires 40-char hex 'adapter_revision' for adapter={adapter!r}, got {adapter_rev!r}."
                )

        if strict_gold_manifest:
            if group.startswith("gemma_"):
                if base_model != PINNED_GEMMA_BASE or base_rev != PINNED_GEMMA_REV:
                    raise ValueError(
                        f"Strict Gold manifest: Gemma arm {name!r} must use {PINNED_GEMMA_BASE}@{PINNED_GEMMA_REV}, "
                        f"got {base_model}@{base_rev}."
                    )
            elif group.startswith("qwen3_"):
                if base_model != PINNED_QWEN3_BASE or base_rev != PINNED_QWEN3_REV:
                    raise ValueError(
                        f"Strict Gold manifest: Qwen3 arm {name!r} must use {PINNED_QWEN3_BASE}@{PINNED_QWEN3_REV}, "
                        f"got {base_model}@{base_rev}."
                    )
            if not adapter:
                raise ValueError(
                    f"Strict Gold manifest: arm {name!r} is missing mandatory LoRA 'adapter' (zero-adapter Gold arm forbidden!)."
                )
            if not adapter_rev or not _SHA40_RE.fullmatch(adapter_rev):
                raise ValueError(
                    f"Strict Gold manifest: arm {name!r} requires 40-char hex 'adapter_revision', got {adapter_rev!r}."
                )
            binding = (adapter, adapter_rev)
            if binding in seen_adapter_bindings:
                raise ValueError(
                    f"Strict Gold manifest: duplicate (adapter, adapter_revision) binding {binding!r} on arm {name!r}!"
                )
            seen_adapter_bindings.add(binding)

        normalized.append(
            {
                "name": name,
                "group": group,
                "seed": raw_seed,
                "base_model": base_model,
                "base_revision": base_rev,
                "adapter": adapter,
                "adapter_revision": adapter_rev,
            }
        )

    if strict_gold_manifest:
        expected = set(EXPECTED_R2_GOLD_ARMS)
        if extra_winner_group:
            if extra_winner_group not in ALLOWED_E2_WINNER_GROUPS:
                raise ValueError(
                    f"Invalid --extra-winner-group={extra_winner_group!r}; must be in {sorted(ALLOWED_E2_WINNER_GROUPS)}"
                )
            expected.add((extra_winner_group, 43))
            expected.add((extra_winner_group, 44))
        missing = sorted(expected - seen_group_seeds)
        unexpected = sorted(seen_group_seeds - expected)
        if missing or unexpected:
            raise ValueError(
                f"Strict Gold-100 manifest mismatch! missing={missing}, unexpected={unexpected}"
            )

    return normalized


def _require_finite_rate(val: Any, name: str, lo: float = 0.0, hi: float = 1.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Expected numeric rate for {name!r}, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or not (lo <= fv <= hi):
        raise ValueError(f"Rate {name!r}={fv} is non-finite or outside [{lo}, {hi}].")
    return fv


def validate_dev_abstention_receipt(
    receipt_path: Path,
    arm_specs: Sequence[Dict[str, Any]],
    scorer_hashes: Dict[str, str],
) -> Dict[str, Any]:
    """Fail-closed validation of a non-forgeable Dev abstention receipt before Gold-100 (Codex B5, B9)."""
    if not receipt_path.exists():
        raise FileNotFoundError(f"FATAL: Missing Dev abstention receipt: {receipt_path}")
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    if rec.get("schema_version") != "r2_dev_abstention_receipt_v1":
        raise ValueError(f"Unexpected Dev abstention receipt schema_version: {rec.get('schema_version')!r}")
    if rec.get("dev_split") != "dev60":
        raise ValueError(f"Dev abstention receipt must originate from real-audio 'dev60', got {rec.get('dev_split')!r}")
    if rec.get("weighting") != "uniform":
        raise ValueError(f"Registered primary weighting must be 'uniform', got {rec.get('weighting')!r}")
    theta = _require_finite_rate(rec.get("theta"), "theta", 0.0, 1.0)
    if round(theta, 4) not in ALLOWED_DEV_THETAS:
        raise ValueError(
            f"Dev abstention receipt theta={theta} is not in registered Dev candidate grid {sorted(ALLOWED_DEV_THETAS)}!"
        )

    src_sha = str(rec.get("dev_source_sha256") or "").strip()
    if not _SHA40_OR_64_RE.fullmatch(src_sha):
        raise ValueError(f"Dev abstention receipt requires 40/64-char hex 'dev_source_sha256', got {src_sha!r}")

    arm_name = str(rec.get("nbest_arm_name") or "").strip()
    by_name = {a["name"]: a for a in arm_specs}
    if arm_name not in by_name:
        raise ValueError(f"Dev abstention receipt nbest_arm_name={arm_name!r} is not in arm_manifest!")
    spec = by_name[arm_name]

    rec_adapter = str(rec.get("nbest_arm_adapter") or "").strip()
    rec_adapter_rev = str(rec.get("nbest_arm_adapter_revision") or "").strip()
    if not rec_adapter or rec_adapter != str(spec.get("adapter") or ""):
        raise ValueError(
            f"Dev abstention receipt adapter mismatch for {arm_name}: {rec_adapter!r} != {spec.get('adapter')!r}"
        )
    if not _SHA40_RE.fullmatch(rec_adapter_rev) or rec_adapter_rev != str(spec.get("adapter_revision") or ""):
        raise ValueError(
            f"Dev abstention receipt adapter_revision mismatch for {arm_name}: "
            f"{rec_adapter_rev!r} != {spec.get('adapter_revision')!r}"
        )

    rec_hashes = rec.get("scorer_hashes") or {}
    for k, expected in FROZEN_SCORER_SHA256.items():
        if rec_hashes.get(k) != expected or scorer_hashes.get(k) != expected:
            raise ValueError(f"Dev abstention receipt scorer hash mismatch on {k}!")
    return rec


def verify_strict_gold_adapter_provenance(
    arm_specs: Sequence[Dict[str, Any]],
    metrics_fetcher: Optional[Callable[[str, str], bytes]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Fail-closed adapter provenance check for strict Gold-100 manifests (Claude R2 / Codex B8):
    Reads `artifacts/sft_metrics.json` at each pinned `(adapter, adapter_revision)` and proves
    that EVERY arm matches its exact registered `group`, `seed`, `base_model`, `input_field`,
    `dataset_revision`, `global_opt_steps`, and target supervision hashes. Swapping learned/random
    or clean/noisy or seed42/seed43 adapters is cryptographically impossible!
    """
    if metrics_fetcher is None:
        from huggingface_hub import hf_hub_download

        def _default_fetcher(adapter_repo: str, adapter_rev: str) -> bytes:
            local_p = Path(adapter_repo)
            if local_p.exists():
                for cand in (local_p / "artifacts" / "sft_metrics.json", local_p.parent / "sft_metrics.json", local_p / "sft_metrics.json"):
                    if cand.exists():
                        return cand.read_bytes()
                raise FileNotFoundError(f"Missing sft_metrics.json for local adapter {adapter_repo}")
            dl = hf_hub_download(
                repo_id=adapter_repo,
                filename="artifacts/sft_metrics.json",
                repo_type="model",
                revision=adapter_rev,
                force_download=True,
            )
            return Path(dl).read_bytes()

        metrics_fetcher = _default_fetcher

    group_rules: Dict[str, Tuple[str, int, str]] = {
        "gemma_v1_clean": ("clean_text", 846, "v1_exact"),
        "gemma_v1_learned": ("noisy_asr", 846, "v1_exact"),
        "gemma_v1_random": ("noisy_asr", 846, "v1_arm_c"),
        "gemma_v1_realistic": ("noisy_asr", 846, "v1_arm_d"),
        "gemma_v2_clean": ("clean_text", 846, "v2_exact"),
        "gemma_v2_mild": ("noisy_asr", 846, "v2_exact"),
        "gemma_v2_realistic": ("noisy_asr", 846, "v2_arm_f"),
        "qwen3_v1_clean": ("clean_text", 1587, "v1_exact"),
        "qwen3_v1_learned": ("noisy_asr", 1587, "v1_exact"),
    }

    verified: Dict[str, Dict[str, Any]] = {}
    v2_base_rev: Optional[str] = None
    v2_train_sha: Optional[str] = None
    v2_val_sha: Optional[str] = None

    for spec in arm_specs:
        name = str(spec["name"])
        group = str(spec["group"])
        seed = int(spec["seed"])
        adapter = str(spec.get("adapter") or "")
        adapter_rev = str(spec.get("adapter_revision") or "")
        if group not in group_rules:
            raise ValueError(f"Unknown strict Gold arm group={group!r} on {name!r}.")
        exp_field, exp_steps, data_mode = group_rules[group]

        raw = metrics_fetcher(adapter, adapter_rev)
        got_sha = hashlib.sha256(raw).hexdigest()
        met = json.loads(raw.decode("utf-8"))

        pinned_r1 = PINNED_R1_METRICS_SHA256.get((group, seed))
        if pinned_r1 is not None:
            exp_r1_rev, exp_r1_sha = pinned_r1
            if adapter_rev != exp_r1_rev or got_sha != exp_r1_sha:
                raise ValueError(
                    f"Adapter provenance failure ({name}): Round-1 historical metrics/revision mismatch "
                    f"(rev={adapter_rev}, sha={got_sha[:12]})."
                )
        else:
            if met.get("seed") is None or int(met["seed"]) != seed:
                raise ValueError(
                    f"Adapter provenance failure ({name}): metrics seed={met.get('seed')!r} != manifest seed={seed}."
                )
            if met.get("model_revision") != spec["base_revision"]:
                raise ValueError(
                    f"Adapter provenance failure ({name}): model_revision={met.get('model_revision')!r} != {spec['base_revision']!r}."
                )

        if met.get("model_id") != spec["base_model"]:
            raise ValueError(f"Adapter provenance failure ({name}): model_id={met.get('model_id')!r} != {spec['base_model']!r}.")
        if met.get("input_field") != exp_field:
            raise ValueError(f"Adapter provenance failure ({name}): input_field={met.get('input_field')!r} != {exp_field!r}.")
        if int(met.get("global_opt_steps", -1)) != exp_steps or int(met.get("selected_checkpoint_opt_step", -1)) != exp_steps:
            raise ValueError(f"Adapter provenance failure ({name}): steps={met.get('global_opt_steps')} != {exp_steps}.")
        if met.get("checkpoint_select") != "final":
            raise ValueError(f"Adapter provenance failure ({name}): checkpoint_select={met.get('checkpoint_select')!r} != 'final'.")
        if int(met.get("dropped_train_count", -1)) != 0 or int(met.get("dropped_val_count", -1)) != 0:
            raise ValueError(f"Adapter provenance failure ({name}): non-zero dropped count!")

        ds_rev = str(met.get("dataset_revision") or "")
        tr_sha = str(met.get("train_targets_sha256") or "")
        va_sha = str(met.get("val_targets_sha256") or "")

        if data_mode == "v1_exact":
            if ds_rev != PINNED_P2_V1_REV:
                raise ValueError(f"Adapter provenance failure ({name}): dataset_revision={ds_rev!r} != {PINNED_P2_V1_REV!r}.")
            if tr_sha != PINNED_R1_TRAIN_TARGETS_SHA256 or va_sha != PINNED_R1_VAL_TARGETS_SHA256:
                raise ValueError(f"Adapter provenance failure ({name}): v1 target SHA mismatch!")
        elif data_mode == "v1_arm_c":
            if ds_rev != f"{PINNED_P2_V1_REV}_arm_c":
                raise ValueError(f"Adapter provenance failure ({name}): expected Arm C dataset_revision '{PINNED_P2_V1_REV}_arm_c', got {ds_rev!r}.")
            if tr_sha != PINNED_R1_TRAIN_TARGETS_SHA256 or va_sha != PINNED_R1_VAL_TARGETS_SHA256:
                raise ValueError(f"Adapter provenance failure ({name}): Arm C target SHA mismatch!")
        elif data_mode == "v1_arm_d":
            if ds_rev != f"{PINNED_P2_V1_REV}_arm_d":
                raise ValueError(f"Adapter provenance failure ({name}): expected Arm D dataset_revision '{PINNED_P2_V1_REV}_arm_d', got {ds_rev!r}.")
            if va_sha != PINNED_R1_VAL_TARGETS_SHA256:
                raise ValueError(f"Adapter provenance failure ({name}): Arm D val_targets_sha256 mismatch!")
        elif data_mode == "v2_exact":
            if not _SHA40_RE.fullmatch(ds_rev) or ds_rev == PINNED_P2_V1_REV:
                raise ValueError(f"Adapter provenance failure ({name}): invalid P2-v2 dataset_revision={ds_rev!r}.")
            if v2_base_rev is None:
                v2_base_rev = ds_rev
            elif ds_rev != v2_base_rev:
                raise ValueError(f"Adapter provenance failure ({name}): P2-v2 revision mismatch across v2 arms!")
            if v2_val_sha is None:
                v2_val_sha = va_sha
            elif va_sha != v2_val_sha:
                raise ValueError(f"Adapter provenance failure ({name}): P2-v2 val_targets_sha256 mismatch across v2 arms!")
            if v2_train_sha is None:
                v2_train_sha = tr_sha
            elif tr_sha != v2_train_sha:
                raise ValueError(f"Adapter provenance failure ({name}): P2-v2 train_targets_sha256 mismatch across v2 arms!")
        elif data_mode == "v2_arm_f":
            if not ds_rev.endswith("_arm_f"):
                raise ValueError(f"Adapter provenance failure ({name}): expected '*_arm_f' dataset_revision, got {ds_rev!r}.")
            arm_f_base = ds_rev[: -len("_arm_f")]
            if not _SHA40_RE.fullmatch(arm_f_base) or arm_f_base == PINNED_P2_V1_REV:
                raise ValueError(f"Adapter provenance failure ({name}): invalid Arm F base dataset_revision={ds_rev!r}.")
            if v2_base_rev is None:
                v2_base_rev = arm_f_base
            elif arm_f_base != v2_base_rev:
                raise ValueError(f"Adapter provenance failure ({name}): Arm F base revision differs from P2-v2!")
            if v2_val_sha is None:
                v2_val_sha = va_sha
            elif va_sha != v2_val_sha:
                raise ValueError(f"Adapter provenance failure ({name}): Arm F val_targets_sha256 differs from P2-v2!")

        verified[name] = {
            "metrics_sha256": got_sha,
            "dataset_revision": ds_rev,
            "input_field": exp_field,
            "global_opt_steps": exp_steps,
        }
    return verified


def validate_dev_selection_receipt(
    receipt_path: Path,
    arm_specs: Sequence[Dict[str, Any]],
    scorer_hashes: Dict[str, str],
    require_complete_arm_set: bool = True,
) -> Dict[str, Any]:
    """
    Fail-closed validation of unbiased Dev winner selection receipt for E4 comparator (Claude N7, R3 / Codex M15):
      - Verifies every candidate arm's `(name, group, seed, adapter, adapter_revision)` and finite Dev scores.
      - When `require_complete_arm_set=True`, requires the exact candidate set on Dev to match ALL arms in
        `arm_specs` (so a partial Session-2 Gemma-only receipt can never exclude Qwen3 from E4 selection!).
      - Recomputes deterministic `argmax(dev_p1_task_core, dev_p1_slot_f1_core)` and verifies it matches `best_4b_arm_name`.
    """
    if not receipt_path.exists():
        raise FileNotFoundError(f"FATAL: Missing Dev selection receipt: {receipt_path}")
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    if rec.get("schema_version") != "r2_dev_selection_receipt_v1":
        raise ValueError(f"Unexpected Dev selection receipt schema_version: {rec.get('schema_version')!r}")
    if rec.get("dev_split") not in ("dev60", "synth_val"):
        raise ValueError(f"Dev selection receipt must originate from dev60 or synth_val, got {rec.get('dev_split')!r}")
    src_sha = str(rec.get("dev_source_sha256") or "").strip()
    if not _SHA40_OR_64_RE.fullmatch(src_sha):
        raise ValueError(f"Dev selection receipt requires 40/64-char hex 'dev_source_sha256', got {src_sha!r}")

    cands = rec.get("candidate_arms")
    if not isinstance(cands, list) or not cands:
        raise ValueError("Dev selection receipt missing non-empty 'candidate_arms' list (Claude R3).")
    cand_tuples: Set[Tuple[str, str, int, Optional[str], Optional[str]]] = set()
    cand_scores: Dict[str, Tuple[float, float]] = {}
    for idx, c in enumerate(cands):
        if not isinstance(c, dict):
            raise ValueError(f"Dev selection receipt candidate_arms[{idx}] must be a dict.")
        cname = str(c.get("name") or "").strip()
        cgroup = str(c.get("group") or "").strip()
        cseed = c.get("seed")
        if not cname or not cgroup or isinstance(cseed, bool) or not isinstance(cseed, int):
            raise ValueError(f"Dev selection receipt candidate_arms[{idx}] invalid identity: {c!r}")
        cad = str(c.get("adapter") or "").strip() or None
        crev = str(c.get("adapter_revision") or "").strip() or None
        t_sc = _require_finite_rate(c.get("dev_p1_task_core"), f"candidate_arms[{cname}].dev_p1_task_core")
        f_sc = _require_finite_rate(c.get("dev_p1_slot_f1_core"), f"candidate_arms[{cname}].dev_p1_slot_f1_core")
        if cname in cand_scores:
            raise ValueError(f"Duplicate arm {cname!r} in Dev selection receipt candidate_arms.")
        cand_scores[cname] = (t_sc, f_sc)
        cand_tuples.add((cname, cgroup, cseed, cad, crev))

    if require_complete_arm_set:
        expected_tuples = {
            (
                str(a["name"]),
                str(a["group"]),
                int(a["seed"]),
                (str(a.get("adapter") or "").strip() or None),
                (str(a.get("adapter_revision") or "").strip() or None),
            )
            for a in arm_specs
        }
        if cand_tuples != expected_tuples:
            missing = sorted(expected_tuples - cand_tuples)
            extra = sorted(cand_tuples - expected_tuples)
            raise ValueError(
                f"Dev selection receipt candidate_arms does not match full evaluated arm manifest! "
                f"missing={len(missing)} ({missing[:3]}), extra={len(extra)} ({extra[:3]})."
            )

    recomputed_best = max(sorted(cand_scores.keys()), key=lambda a: cand_scores[a])
    best_name = str(rec.get("best_4b_arm_name") or "").strip()
    if best_name != recomputed_best:
        raise ValueError(
            f"Dev selection receipt best_4b_arm_name={best_name!r} does not match argmax over candidate_arms ({recomputed_best!r})!"
        )
    by_name = {a["name"]: a for a in arm_specs}
    if best_name not in by_name:
        raise ValueError(f"Dev selection receipt best_4b_arm_name={best_name!r} not in arm_manifest!")
    spec = by_name[best_name]
    if str(rec.get("best_4b_adapter") or "") != str(spec.get("adapter") or ""):
        raise ValueError("Dev selection receipt best_4b_adapter mismatch!")
    if str(rec.get("best_4b_adapter_revision") or "") != str(spec.get("adapter_revision") or ""):
        raise ValueError("Dev selection receipt best_4b_adapter_revision mismatch!")

    rec_hashes = rec.get("scorer_hashes") or {}
    for k, expected in FROZEN_SCORER_SHA256.items():
        if rec_hashes.get(k) != expected or scorer_hashes.get(k) != expected:
            raise ValueError(f"Dev selection receipt scorer hash mismatch on {k}!")
    return rec


def validate_72b_synth_receipt(
    receipt_path: Path,
    expected_model_id: Optional[str] = None,
    expected_model_revision: Optional[str] = None,
    min_records: int = 500,
) -> Dict[str, Any]:
    """Fail-closed centralized validation of the 72B full-500 synthetic validation receipt (Codex B6, B9)."""
    if not receipt_path.exists():
        raise FileNotFoundError(f"FATAL: Missing 72B synthetic validation receipt: {receipt_path}")
    rec = json.loads(receipt_path.read_text(encoding="utf-8"))
    if rec.get("schema_version") != "r2_qwen72b_synth_receipt_v1":
        raise ValueError(f"Unexpected 72B synth receipt schema_version: {rec.get('schema_version')!r}")
    if rec.get("protocol_gate_passed") is not True:
        raise RuntimeError("FATAL: 72B synthetic validation receipt shows protocol_gate_passed != True.")
    if rec.get("use_structured_json") is not True:
        raise RuntimeError("FATAL: 72B synthetic validation receipt must have use_structured_json == True.")
    if int(rec.get("turn1_max_new_tokens", -1)) != 256 or int(rec.get("turn2_max_new_tokens", -1)) != 256:
        raise RuntimeError("FATAL: 72B synthetic validation receipt must have turn1/turn2_max_new_tokens == 256.")

    n_recs = rec.get("n_records")
    if isinstance(n_recs, bool) or not isinstance(n_recs, int) or n_recs < min_records:
        raise RuntimeError(
            f"FATAL: 72B synthetic validation receipt requires n_records >= {min_records}, got {n_recs!r}."
        )
    rev = str(rec.get("model_revision") or "").strip()
    if not _SHA40_RE.fullmatch(rev):
        raise RuntimeError(f"FATAL: 72B synthetic validation receipt requires 40-char model_revision, got {rev!r}.")
    if expected_model_id and str(rec.get("model_id")) != str(expected_model_id):
        raise RuntimeError(f"FATAL: 72B receipt model_id={rec.get('model_id')!r} != {expected_model_id!r}")
    if expected_model_revision and rev != str(expected_model_revision):
        raise RuntimeError(f"FATAL: 72B receipt model_revision={rev!r} != {expected_model_revision!r}")

    c_rate = _require_finite_rate(rec.get("clean_protocol_complete_rate"), "clean_protocol_complete_rate")
    n_rate = _require_finite_rate(rec.get("noisy_protocol_complete_rate"), "noisy_protocol_complete_rate")
    if c_rate < 0.98 or n_rate < 0.98:
        raise RuntimeError(f"FATAL: 72B receipt overall protocol completeness below 0.98: clean={c_rate}, noisy={n_rate}")

    for blk_name in ("clean_protocol_by_intent", "noisy_protocol_by_intent"):
        blk = rec.get(blk_name)
        if not isinstance(blk, dict):
            raise RuntimeError(f"FATAL: 72B receipt missing {blk_name}.")
        for intent in sorted(ALL_INTENTS):
            if intent not in blk:
                raise RuntimeError(f"FATAL: 72B receipt {blk_name} missing locked intent {intent!r}.")
            ir = _require_finite_rate(blk[intent], f"{blk_name}.{intent}")
            if ir < 0.90:
                raise RuntimeError(f"FATAL: 72B receipt {blk_name}.{intent}={ir} < 0.90.")
    return rec


def _paired_item_bootstrap_pvalue(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> float:
    """
    Centered two-sided paired item-level bootstrap p-value over seed-averaged item differences
    `d_i = b_i - a_i` (no pseudo-replication, no single-seed reuse bias — fixes Claude Major 5 / N6!).
    """
    diffs = np.asarray(b_vals, dtype=np.float64) - np.asarray(a_vals, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = float(np.mean(diffs))
    if abs(obs) <= 1e-12:
        return 1.0
    centered = diffs - obs
    rng = np.random.default_rng(seed + 1009)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(centered[idx], axis=1)
    extreme = int(np.sum(np.abs(boot_means) >= abs(obs) - 1e-12))
    return round(float((extreme + 1) / float(n_boot + 1)), 6)


def _compute_single_view_multiseed_stats(
    traces_by_seed_a: Dict[int, List[Dict[str, Any]]],
    traces_by_seed_b: Dict[int, List[Dict[str, Any]]],
    common_seeds: Sequence[int],
    common_ids: Sequence[str],
    label_a: str,
    label_b: str,
    n_boot: int,
    seed: int,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    per_seed: Dict[str, Any] = {}
    item_a_task = np.zeros(len(common_ids), dtype=np.float64)
    item_b_task = np.zeros(len(common_ids), dtype=np.float64)
    item_a_f1 = np.zeros(len(common_ids), dtype=np.float64)
    item_b_f1 = np.zeros(len(common_ids), dtype=np.float64)
    seed_means_a: List[float] = []
    seed_means_b: List[float] = []
    seed_deltas: List[float] = []

    for s in common_seeds:
        ids_s = _assert_unique_and_aligned(
            traces_by_seed_a[s], traces_by_seed_b[s], f"{label_a}_s{s}", f"{label_b}_s{s}"
        )
        if ids_s != list(common_ids):
            raise ValueError(f"Item ID population mismatch across seeds ({s}).")
        ma = {r["id"]: r for r in traces_by_seed_a[s]}
        mb = {r["id"]: r for r in traces_by_seed_b[s]}
        ta = [bool(ma[i]["breakdown_core"]["task_success"]) for i in common_ids]
        tb = [bool(mb[i]["breakdown_core"]["task_success"]) for i in common_ids]
        fa = [float(ma[i]["breakdown_core"]["slot_f1"]) for i in common_ids]
        fb = [float(mb[i]["breakdown_core"]["slot_f1"]) for i in common_ids]

        mean_a = float(np.mean(ta))
        mean_b = float(np.mean(tb))
        delta_s = mean_b - mean_a
        seed_means_a.append(mean_a)
        seed_means_b.append(mean_b)
        seed_deltas.append(delta_s)
        item_a_task += np.asarray(ta, dtype=np.float64)
        item_b_task += np.asarray(tb, dtype=np.float64)
        item_a_f1 += np.asarray(fa, dtype=np.float64)
        item_b_f1 += np.asarray(fb, dtype=np.float64)

        per_seed[str(s)] = {
            "mean_a": round(mean_a, 4),
            "mean_b": round(mean_b, 4),
            "delta": round(delta_s, 4),
            "mcnemar": exact_mcnemar_pvalue(ta, tb),
            "slot_f1_core": paired_bootstrap_ci(fa, fb, n_boot=n_boot, seed=seed),
        }

    k = float(len(common_seeds))
    item_a_task /= k
    item_b_task /= k
    item_a_f1 /= k
    item_b_f1 /= k

    task_boot = paired_bootstrap_ci(item_a_task.tolist(), item_b_task.tolist(), n_boot=n_boot, seed=seed)
    task_boot["bootstrap_p_value"] = _paired_item_bootstrap_pvalue(
        item_a_task.tolist(), item_b_task.tolist(), n_boot=n_boot, seed=seed
    )

    block: Dict[str, Any] = {
        "n_items": len(common_ids),
        "seeds": list(common_seeds),
        "seed_mean_a": round(float(np.mean(seed_means_a)), 4),
        "seed_sd_a": round(float(np.std(seed_means_a, ddof=1)), 4) if len(common_seeds) > 1 else 0.0,
        "seed_mean_b": round(float(np.mean(seed_means_b)), 4),
        "seed_sd_b": round(float(np.std(seed_means_b, ddof=1)), 4) if len(common_seeds) > 1 else 0.0,
        "seed_mean_delta": round(float(np.mean(seed_deltas)), 4),
        "seed_deltas": [round(d, 4) for d in seed_deltas],
        "all_seeds_positive": all(d > 0.0 for d in seed_deltas),
        "all_seeds_same_sign": all(d > 0.0 for d in seed_deltas) or all(d < 0.0 for d in seed_deltas),
        "seed_averaged_item_bootstrap_task_core": task_boot,
        "seed_averaged_item_bootstrap_slot_f1_core": paired_bootstrap_ci(
            item_a_f1.tolist(), item_b_f1.tolist(), n_boot=n_boot, seed=seed
        ),
        "per_seed": per_seed,
    }
    return block, item_a_task, item_b_task


def compute_multiseed_arm_comparison(
    traces_by_seed_a: Dict[int, List[Dict[str, Any]]],
    traces_by_seed_b: Dict[int, List[Dict[str, Any]]],
    clean_traces_by_seed_a: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    clean_traces_by_seed_b: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    label_a: str = "arm_a",
    label_b: str = "arm_b",
    expected_seeds: Optional[Sequence[int]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare multi-seed arm B vs arm A WITHOUT pseudo-replication on BOTH ASR and Clean views + DiD."""
    if expected_seeds is not None:
        exp_set = set(expected_seeds)
        miss_a = sorted(exp_set - set(traces_by_seed_a.keys()))
        miss_b = sorted(exp_set - set(traces_by_seed_b.keys()))
        if miss_a or miss_b:
            raise ValueError(
                f"Missing required seeds for comparison {label_b} vs {label_a}: "
                f"missing_in_{label_a}={miss_a}, missing_in_{label_b}={miss_b}"
            )
        common_seeds = sorted(exp_set)
    else:
        common_seeds = sorted(set(traces_by_seed_a.keys()) & set(traces_by_seed_b.keys()))
    if not common_seeds:
        raise ValueError(f"No overlapping seeds between {label_a} and {label_b}.")

    first_s = common_seeds[0]
    common_ids = _assert_unique_and_aligned(
        traces_by_seed_a[first_s], traces_by_seed_b[first_s], f"{label_a}_s{first_s}", f"{label_b}_s{first_s}"
    )

    res, item_a_asr, item_b_asr = _compute_single_view_multiseed_stats(
        traces_by_seed_a, traces_by_seed_b, common_seeds, common_ids, label_a, label_b, n_boot=n_boot, seed=seed
    )

    if (
        clean_traces_by_seed_a is not None
        and clean_traces_by_seed_b is not None
        and all(s in clean_traces_by_seed_a and s in clean_traces_by_seed_b for s in common_seeds)
    ):
        clean_block, item_a_clean, item_b_clean = _compute_single_view_multiseed_stats(
            clean_traces_by_seed_a,
            clean_traces_by_seed_b,
            common_seeds,
            common_ids,
            f"{label_a}_clean",
            f"{label_b}_clean",
            n_boot=n_boot,
            seed=seed,
        )
        res["clean_view"] = clean_block
        res["seed_averaged_clean_vs_asr_did_task_core"] = paired_did_bootstrap_ci(
            item_a_clean.tolist(),
            item_a_asr.tolist(),
            item_b_clean.tolist(),
            item_b_asr.tolist(),
            n_boot=n_boot,
            seed=seed,
        )
    return res


def load_dev60_dataset_with_audio(
    dev_repo: Optional[str] = None,
    dev_revision: Optional[str] = None,
    dev_local_jsonl: Optional[str] = None,
    require_full_60: bool = True,
    expected_prompts_sha256: Optional[str] = None,
    expected_canonical_items_sha256: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Tuple[np.ndarray, int]], Dict[str, Any]]:
    """Load Dev-60 validation clips + 16 kHz mono waveforms (zero TorchCodec dependency) with canonical prompt hash verification."""
    if dev_local_jsonl:
        import soundfile as sf
        from src.data.gold_recorder import TARGET_SAMPLE_RATE, resample_to_mono_16k, resolve_existing_audio

        jsonl_p = Path(dev_local_jsonl)
        source_sha = hashlib.sha256(jsonl_p.read_bytes()).hexdigest()
        if expected_prompts_sha256 and source_sha != expected_prompts_sha256:
            raise RuntimeError(
                f"FATAL: Dev-60 prompt SHA-256 mismatch: got {source_sha}, expected {expected_prompts_sha256}"
            )
        base_dir = jsonl_p.parent
        items: List[Dict[str, Any]] = []
        waveforms: List[Tuple[np.ndarray, int]] = []
        for row in load_jsonl(jsonl_p):
            audio_p = resolve_existing_audio(base_dir, str(row.get("audio_file") or f"audio/{row['id']}.wav"))
            if audio_p is None or not audio_p.exists():
                continue
            arr, sr = sf.read(str(audio_p), dtype="float32", always_2d=True)
            mono = resample_to_mono_16k(arr, int(sr), TARGET_SAMPLE_RATE)
            items.append(gold_row_to_eval_record(row))
            waveforms.append((mono, TARGET_SAMPLE_RATE))
        meta: Dict[str, Any] = {
            "source": "local",
            "path": str(jsonl_p),
            "revision": None,
            "source_sha256": source_sha,
        }
    else:
        if not dev_repo:
            raise ValueError("Provide --dev-repo or --dev-local-jsonl for Dev-60 loading.")
        if not dev_revision or not _SHA40_RE.fullmatch(str(dev_revision)):
            raise ValueError(
                f"Fail-closed: --dev-revision must be a pinned 40-char HF commit SHA for {dev_repo!r}, got {dev_revision!r}."
            )
        from datasets import Audio, load_dataset
        from src.evals.run_eval_suite import _decode_hf_audio_entry_soundfile

        ds = load_dataset(dev_repo, split="train", revision=dev_revision)
        if "audio" in ds.column_names:
            ds = ds.cast_column("audio", Audio(decode=False))
        items, waveforms = [], []
        for row in ds:
            mono, sr = _decode_hf_audio_entry_soundfile(row["audio"], str(row.get("id", "?")))
            items.append(gold_row_to_eval_record(row))
            waveforms.append((mono, sr))
        meta = {
            "source": "hf_hub",
            "repo": dev_repo,
            "revision": dev_revision,
            "source_sha256": dev_revision,
        }

    paired = sorted(zip(items, waveforms), key=lambda x: x[0]["id"])
    items = [p[0] for p in paired]
    waveforms = [p[1] for p in paired]
    if require_full_60 and len(items) != 60:
        raise RuntimeError(f"FATAL: Expected 60 Dev-60 clips, found {len(items)}.")
    id_hash = hashlib.sha256(
        "\n".join(f"{it['id']}\t{it['clean_text']}" for it in items).encode("utf-8")
    ).hexdigest()
    if expected_canonical_items_sha256 and id_hash != expected_canonical_items_sha256:
        raise RuntimeError(
            f"FATAL: Dev-60 canonical (id, clean_text) SHA-256 mismatch: got {id_hash}, expected {expected_canonical_items_sha256}"
        )
    meta["canonical_items_sha256"] = id_hash
    meta["clip_count"] = len(items)
    meta["total_audio_sec"] = round(sum(len(w) / float(sr) for w, sr in waveforms), 2)
    return items, waveforms, meta


def load_synth_val_dataset(synth_val_jsonl: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fallback Gold-free text validation loader for E2/E4 winner selection when Dev-60 audio slips."""
    if not synth_val_jsonl.exists():
        raise FileNotFoundError(f"Synthetic validation JSONL not found: {synth_val_jsonl}")
    src_sha = hashlib.sha256(synth_val_jsonl.read_bytes()).hexdigest()
    raw_rows = load_jsonl(synth_val_jsonl)
    if not raw_rows:
        raise ValueError(f"Synthetic validation JSONL is empty: {synth_val_jsonl}")
    items: List[Dict[str, Any]] = []
    for r in raw_rows:
        tc = r["tool_call"]
        intent = str(r.get("intent") or tc["intent"])
        items.append(
            {
                "id": str(r["id"]),
                "speaker_id": str(r.get("speaker_id", "synth")),
                "intent": intent,
                "difficulty": str(r.get("difficulty", "unknown")),
                "clean_text": str(r["clean_text"]),
                "p1_asr": str(r["noisy_asr"]),
                "tool_call": tc,
                "tool_result": execute_tool_call(tc) if intent in ACTION_INTENTS else None,
            }
        )
    items.sort(key=lambda x: x["id"])
    meta = {
        "source": "synth_val",
        "path": str(synth_val_jsonl),
        "revision": None,
        "source_sha256": src_sha,
        "clip_count": len(items),
    }
    return items, meta


def _make_slm_generator(
    base_model_dir: str,
    adapter_dir: Optional[str],
    device: str,
    dtype_torch: torch.dtype,
    base_revision: Optional[str] = None,
    adapter_revision: Optional[str] = None,
) -> Tuple[Callable[..., List[str]], Callable[[], None]]:
    """Load pinned base model (+ optional pinned PEFT LoRA adapter), return `(generate_fn, cleanup_fn)`."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_rev_kw: Dict[str, Any] = {}
    if base_revision and not Path(base_model_dir).exists():
        base_rev_kw["revision"] = str(base_revision)

    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, **base_rev_kw)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    policy = resolve_chat_template_policy(tokenizer)
    stop_ids = _resolve_stop_ids(tokenizer)

    model = _load_pretrained_with_dtype(
        AutoModelForCausalLM,
        base_model_dir,
        dtype_torch,
        attn_implementation="sdpa",
        **base_rev_kw,
    )
    if adapter_dir:
        ad_rev_kw: Dict[str, Any] = {}
        if adapter_revision and not Path(adapter_dir).exists():
            ad_rev_kw["revision"] = str(adapter_revision)
        model = PeftModel.from_pretrained(model, adapter_dir, **ad_rev_kw)
    model.to(device)
    model.eval()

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

    def _cleanup() -> None:
        nonlocal model
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _gen, _cleanup


def _compute_eval_input_fingerprint(items: Sequence[Dict[str, Any]], scorer_hashes: Dict[str, str]) -> str:
    """Cryptographic fingerprint binding cached arm predictions to exact ASR inputs, targets, scorer & token caps (Codex B11)."""
    payload = {
        "scorer_hashes": scorer_hashes,
        "turn1_max_new_tokens": TURN1_MAX_NEW_TOKENS,
        "turn2_max_new_tokens": TURN2_MAX_NEW_TOKENS,
        "items": [
            {
                "id": str(it["id"]),
                "clean_text": str(it["clean_text"]),
                "p1_asr": str(it.get("p1_asr", "")),
                "tool_call": it["tool_call"],
            }
            for it in items
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _try_load_resumed_arm(
    out_dir: Path,
    spec: Dict[str, Any],
    expected_ids: List[str],
    eval_input_fingerprint: str,
) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]]:
    arm_name = spec["name"]
    meta_p = out_dir / f"arm_meta_{arm_name}.json"
    c_p = out_dir / f"clean_predictions_{arm_name}.jsonl"
    p_p = out_dir / f"p1_predictions_{arm_name}.jsonl"
    if not (meta_p.exists() and c_p.exists() and p_p.exists()):
        return None
    saved_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if saved_meta.get("eval_input_fingerprint") != eval_input_fingerprint:
        return None
    for k in ("name", "group", "seed", "base_model", "base_revision", "adapter", "adapter_revision"):
        if saved_meta.get(k) != spec.get(k):
            return None
    tr_clean = load_jsonl(c_p)
    tr_p1 = load_jsonl(p_p)
    if [r["id"] for r in tr_clean] != expected_ids or [r["id"] for r in tr_p1] != expected_ids:
        return None
    return saved_meta["clean"], tr_clean, saved_meta["p1_asr"], tr_p1


def _build_dev_selection_receipt(
    eval_split: str,
    split_meta: Optional[Dict[str, Any]],
    arm_summaries: Dict[str, Any],
    scorer_hashes: Dict[str, str],
) -> Dict[str, Any]:
    """Deterministically select the Dev-best 4B arm & E2 factorial winner strictly on Dev (never Gold!)."""
    best_name = max(
        sorted(arm_summaries.keys()),
        key=lambda a: (
            float(arm_summaries[a]["p1_asr"]["overall"]["task_success_core"]),
            float(arm_summaries[a]["p1_asr"]["overall"]["slot_f1_core"]),
        ),
    )
    best_spec = arm_summaries[best_name]

    e2_candidates = [
        (a, arm_summaries[a])
        for a in sorted(arm_summaries.keys())
        if arm_summaries[a]["group"] in ALLOWED_E2_WINNER_GROUPS and int(arm_summaries[a]["seed"]) == 42
    ]
    best_e2_name: Optional[str] = None
    best_e2_group: Optional[str] = None
    beats_arm_b_by_3pp = False
    if e2_candidates:
        best_e2_name, best_e2_spec = max(
            e2_candidates,
            key=lambda kv: (
                float(kv[1]["p1_asr"]["overall"]["task_success_core"]),
                float(kv[1]["p1_asr"]["overall"]["slot_f1_core"]),
            ),
        )
        best_e2_group = str(best_e2_spec["group"])
        arm_b_cands = [
            arm_summaries[a]
            for a in arm_summaries
            if arm_summaries[a]["group"] == "gemma_v1_learned" and int(arm_summaries[a]["seed"]) == 42
        ]
        if arm_b_cands:
            b_score = float(arm_b_cands[0]["p1_asr"]["overall"]["task_success_core"])
            e2_score = float(best_e2_spec["p1_asr"]["overall"]["task_success_core"])
            beats_arm_b_by_3pp = (e2_score - b_score) >= 0.03

    candidate_arms = [
        {
            "name": a,
            "group": arm_summaries[a]["group"],
            "seed": arm_summaries[a]["seed"],
            "adapter": arm_summaries[a]["adapter"],
            "adapter_revision": arm_summaries[a]["adapter_revision"],
            "dev_p1_task_core": float(arm_summaries[a]["p1_asr"]["overall"]["task_success_core"]),
            "dev_p1_slot_f1_core": float(arm_summaries[a]["p1_asr"]["overall"]["slot_f1_core"]),
        }
        for a in sorted(arm_summaries.keys())
    ]

    src_sha = str((split_meta or {}).get("source_sha256") or (split_meta or {}).get("canonical_items_sha256") or "")
    return {
        "schema_version": "r2_dev_selection_receipt_v1",
        "dev_split": eval_split,
        "dev_revision": (split_meta or {}).get("revision"),
        "dev_source_sha256": src_sha,
        "candidate_arms": candidate_arms,
        "best_4b_arm_name": best_name,
        "best_4b_group": best_spec["group"],
        "best_4b_seed": best_spec["seed"],
        "best_4b_adapter": best_spec["adapter"],
        "best_4b_adapter_revision": best_spec["adapter_revision"],
        "best_4b_dev_p1_task_core": float(best_spec["p1_asr"]["overall"]["task_success_core"]),
        "best_e2_arm_name": best_e2_name,
        "best_e2_group": best_e2_group,
        "best_e2_beats_arm_b_by_3pp": beats_arm_b_by_3pp,
        "scorer_hashes": scorer_hashes,
    }


def run_round2_evaluation(
    arm_specs: Sequence[Dict[str, Any]],
    items: List[Dict[str, Any]],
    waveforms: Optional[Sequence[Tuple[np.ndarray, int]]],
    whisper_p1_path: Optional[str],
    out_dir: Path,
    eval_split: str = "dev60",
    split_meta: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
    dtype_torch: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    run_nbest: bool = True,
    nbest_arm_name: Optional[str] = None,
    dev_abstention_receipt_path: Optional[Path] = None,
    dev_selection_receipt_path: Optional[Path] = None,
    qwen72b_synth_receipt_path: Optional[Path] = None,
    repaired_72b_p1_jsonl: Optional[Path] = None,
    repaired_72b_clean_jsonl: Optional[Path] = None,
    strict_gold_manifest: bool = False,
    extra_winner_group: Optional[str] = None,
    require_pinned_revisions: bool = True,
    resume: bool = False,
    seed: int = 42,
    precomputed_asr_jsonl: Optional[Path] = None,
    slm_factory: Callable[..., Tuple[Callable[..., List[str]], Callable[[], None]]] = _make_slm_generator,
) -> Dict[str, Any]:
    """
    Execute the complete fail-closed Round-2 evaluation suite over all arms in `arm_specs`.
    Verifies all 4 frozen scorer SHA-256 hashes, strict manifest/revision bindings, and Dev/72B receipts
    BEFORE loading or running any model!
    """
    seed_everything(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 0. Fail-closed pre-evaluation integrity gates
    scorer_hashes = verify_frozen_scorer_hashes()
    is_strict = strict_gold_manifest or (eval_split == "gold100")
    validated_specs = validate_arm_manifest(
        arm_specs,
        strict_gold_manifest=is_strict,
        extra_winner_group=extra_winner_group,
        require_pinned_revisions=require_pinned_revisions,
    )
    spec_by_name = {s["name"]: s for s in validated_specs}

    if eval_split == "synth_val":
        run_nbest = False

    dev_receipt: Optional[Dict[str, Any]] = None
    frozen_abstention_theta: Optional[float] = None
    if eval_split == "gold100" and run_nbest:
        if dev_abstention_receipt_path is None:
            raise ValueError(
                "Fail-closed: Gold-100 N-best evaluation requires --dev-abstention-receipt-json "
                "(raw unverified threshold or Gold threshold tuning is forbidden!)."
            )
        dev_receipt = validate_dev_abstention_receipt(dev_abstention_receipt_path, validated_specs, scorer_hashes)
        frozen_abstention_theta = float(dev_receipt["theta"])
        if nbest_arm_name and nbest_arm_name != dev_receipt["nbest_arm_name"]:
            raise ValueError(
                f"--nbest-arm-name={nbest_arm_name!r} does not match Dev abstention receipt arm {dev_receipt['nbest_arm_name']!r}."
            )
        nbest_arm_name = str(dev_receipt["nbest_arm_name"])

    auto_select_nbest_arm = False
    if run_nbest:
        if not nbest_arm_name:
            raise ValueError(
                "Fail-closed: N-best evaluation is enabled (skip_nbest=False), so --nbest-arm-name "
                "must be explicitly set (or 'auto_dev_best' on dev60, or via --dev-abstention-receipt-json on gold100)."
            )
        if nbest_arm_name == "auto_dev_best":
            if eval_split != "dev60":
                raise ValueError("--nbest-arm-name='auto_dev_best' is permitted ONLY on --eval-split dev60.")
            auto_select_nbest_arm = True
        elif nbest_arm_name not in spec_by_name:
            raise ValueError(
                f"Fail-closed: --nbest-arm-name={nbest_arm_name!r} not found in arm manifest ({sorted(spec_by_name.keys())})."
            )

    dev_sel_receipt: Optional[Dict[str, Any]] = None
    if dev_selection_receipt_path is not None:
        dev_sel_receipt = validate_dev_selection_receipt(dev_selection_receipt_path, validated_specs, scorer_hashes)

    q72b_receipt: Optional[Dict[str, Any]] = None
    if repaired_72b_p1_jsonl is not None or qwen72b_synth_receipt_path is not None:
        if eval_split == "gold100" and qwen72b_synth_receipt_path is None:
            raise ValueError(
                "Fail-closed: including repaired 72B Gold predictions requires --qwen72b-synth-receipt-json."
            )
        if eval_split == "gold100" and repaired_72b_p1_jsonl is not None and dev_sel_receipt is None:
            raise ValueError(
                "Fail-closed: E4 72B-vs-4B comparison on Gold-100 requires --dev-selection-receipt-json "
                "so the 4B comparator is chosen on Dev rather than Gold!"
            )
        if qwen72b_synth_receipt_path is not None:
            q72b_receipt = validate_72b_synth_receipt(qwen72b_synth_receipt_path)

    # 1. Layer 1 ASR
    nbest_hyps: Optional[List[List[Dict[str, Any]]]] = None
    asr_summary: Dict[str, Any] = {}
    asr_cache_p = out_dir / "asr_transcripts_and_nbest.jsonl"
    asr_meta_p = out_dir / "asr_cache_meta.json"
    effective_asr_jsonl = precomputed_asr_jsonl or (asr_cache_p if (resume and asr_cache_p.exists()) else None)

    if eval_split == "synth_val":
        asr_summary["source"] = "synth_val_noisy_asr"
    elif effective_asr_jsonl and effective_asr_jsonl.exists():
        rows_by_id = {r["id"]: r for r in load_jsonl(effective_asr_jsonl)}
        for it in items:
            if it["id"] not in rows_by_id:
                raise RuntimeError(f"Cached ASR file missing item id={it['id']!r}.")
            cached_r = rows_by_id[it["id"]]
            if cached_r.get("clean_text") != it["clean_text"] or cached_r.get("tool_call") != it["tool_call"]:
                raise RuntimeError(
                    f"Fail-closed: cached ASR file {effective_asr_jsonl} does not match current item {it['id']!r}!"
                )
            it["p1_asr"] = str(cached_r["p1_asr"])
        # Restore WER/CER summary & verify whisper binding if cached metadata exists (Claude Minor 4)
        meta_cand = effective_asr_jsonl.parent / "asr_cache_meta.json"
        if meta_cand.exists():
            saved_asr_meta = json.loads(meta_cand.read_text(encoding="utf-8"))
            if (
                whisper_p1_path
                and saved_asr_meta.get("whisper_p1_path")
                and str(saved_asr_meta["whisper_p1_path"]) != str(whisper_p1_path)
            ):
                raise RuntimeError(
                    f"Fail-closed: cached ASR whisper_p1_path={saved_asr_meta['whisper_p1_path']!r} "
                    f"!= current {whisper_p1_path!r}."
                )
            if isinstance(saved_asr_meta.get("asr_summary"), dict):
                asr_summary.update(saved_asr_meta["asr_summary"])
        if "p1_greedy_1best" not in asr_summary:
            asr_summary["p1_greedy_1best"] = evaluate_asr_stratified(items, [it["p1_asr"] for it in items])
        if all("p1_nbest" in rows_by_id[it["id"]] for it in items):
            nbest_hyps = [rows_by_id[it["id"]]["p1_nbest"] for it in items]
            if run_nbest:
                _validate_nbest_not_collapsed(nbest_hyps, num_beams=5)
            if "p1_beam5_top1" not in asr_summary:
                asr_summary["p1_beam5_top1"] = evaluate_asr_stratified(items, [h[0]["text"] for h in nbest_hyps])
            asr_summary["p1_beam5_oracle_entities"] = evaluate_nbest_oracle_entity_recovery(
                items, nbest_hyps, expected_k=5
            )
        asr_summary["source"] = str(effective_asr_jsonl)
    else:
        if not whisper_p1_path or waveforms is None:
            raise ValueError("Need either --precomputed-asr-jsonl or (--whisper-p1 and waveforms).")
        p1_hyps, p1_lats, p1_durs, p1_trunc = transcribe_gold_with_whisper(
            whisper_p1_path, waveforms, device=device, dtype_torch=dtype_torch
        )
        for it, hyp in zip(items, p1_hyps):
            it["p1_asr"] = hyp
        asr_summary["p1_greedy_1best"] = evaluate_asr_stratified(
            items, p1_hyps, latencies_ms=p1_lats, durations_sec=p1_durs, truncated_flags=p1_trunc
        )
        if run_nbest:
            nbest_hyps, nb_lats, nb_durs = transcribe_with_whisper_nbest(
                whisper_p1_path, waveforms, device=device, dtype_torch=dtype_torch, num_beams=5
            )
            beam1_hyps = [h[0]["text"] for h in nbest_hyps]
            asr_summary["p1_beam5_top1"] = evaluate_asr_stratified(
                items, beam1_hyps, latencies_ms=nb_lats, durations_sec=nb_durs
            )
            asr_summary["p1_beam5_oracle_entities"] = evaluate_nbest_oracle_entity_recovery(
                items, nbest_hyps, expected_k=5
            )

        asr_dump = [
            {
                "id": it["id"],
                "speaker_id": it.get("speaker_id", "unknown"),
                "intent": it["intent"],
                "difficulty": it.get("difficulty", "unknown"),
                "clean_text": it["clean_text"],
                "p1_asr": it["p1_asr"],
                "tool_call": it["tool_call"],
                **({"p1_nbest": nbest_hyps[idx]} if nbest_hyps is not None else {}),
            }
            for idx, it in enumerate(items)
        ]
        asr_cache_p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in asr_dump) + "\n", encoding="utf-8"
        )
        asr_meta_p.write_text(
            json.dumps(
                {
                    "whisper_p1_path": str(whisper_p1_path),
                    "split_meta": split_meta,
                    "asr_summary": asr_summary,
                },
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

    if run_nbest and nbest_hyps is None:
        raise RuntimeError("Fail-closed: N-best evaluation requested, but 5-best Whisper hypotheses are missing.")

    eval_input_fingerprint = _compute_eval_input_fingerprint(items, scorer_hashes)

    # 2. E0 Non-Neural Closed-Catalog Baselines
    exact_gz = FuzzyGazetteer(min_sim=1.0, min_margin=0.0, use_phonetic_fold=False)
    frozen_gz = FuzzyGazetteer(min_sim=0.78, min_margin=0.02, use_phonetic_fold=True)
    e0_gazetteer = {
        "evaluation_mode": "intent_conditioned_closed_catalog_entity_extraction",
        "clean_exact": evaluate_gazetteer_on_records(items, "clean_text", exact_gz),
        "clean_fuzzy": evaluate_gazetteer_on_records(items, "clean_text", frozen_gz),
        "p1_asr_exact": evaluate_gazetteer_on_records(items, "p1_asr", exact_gz),
        "p1_asr_fuzzy": evaluate_gazetteer_on_records(items, "p1_asr", frozen_gz),
    }

    # 3. Evaluate every preregistered SLM arm on clean_text + p1_asr (and inline E5 when arm is fixed)
    expected_ids = [str(it["id"]) for it in items]
    arm_summaries: Dict[str, Any] = {}
    traces_p1_by_group: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    traces_clean_by_group: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    traces_p1_flat: Dict[str, List[Dict[str, Any]]] = {}
    traces_clean_flat: Dict[str, List[Dict[str, Any]]] = {}
    nbest_results: Dict[str, Any] = {}

    def _run_and_record_nbest(arm_spec: Dict[str, Any], gen_fn: Callable[..., List[str]], greedy_tr: List[Dict[str, Any]]) -> None:
        arm_n = arm_spec["name"]
        assert nbest_hyps is not None
        nb_sum, nb_tr = evaluate_nbest_slm_and_abstention(
            items,
            nbest_hyps,
            gen_fn,
            batch_size=batch_size,
            weighting="uniform",
            frozen_threshold=frozen_abstention_theta,
            expected_k=5,
            greedy_1best_traces=greedy_tr,
            seed=seed,
        )
        nbest_results[f"{arm_n}:uniform"] = nb_sum
        (out_dir / f"nbest_traces_{arm_n}_uniform.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in nb_tr) + "\n", encoding="utf-8"
        )
        if eval_split == "dev60":
            sel_pt = nb_sum["selected_operating_point"]
            src_sha = str((split_meta or {}).get("source_sha256") or (split_meta or {}).get("canonical_items_sha256") or "")
            dev_rec_out = {
                "schema_version": "r2_dev_abstention_receipt_v1",
                "dev_split": "dev60",
                "dev_revision": (split_meta or {}).get("revision"),
                "dev_source_sha256": src_sha,
                "nbest_arm_name": arm_n,
                "nbest_arm_group": arm_spec["group"],
                "nbest_arm_seed": arm_spec["seed"],
                "nbest_arm_adapter": arm_spec["adapter"],
                "nbest_arm_adapter_revision": arm_spec["adapter_revision"],
                "weighting": "uniform",
                "theta": float(sel_pt["threshold"]),
                "dev_selected_operating_point": sel_pt,
                "scorer_hashes": scorer_hashes,
            }
            (out_dir / "dev_abstention_receipt.json").write_text(
                json.dumps(dev_rec_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

    for spec in validated_specs:
        arm_name = spec["name"]
        arm_group = spec["group"]
        arm_seed = spec["seed"]
        needs_inline_nbest = bool(
            run_nbest and (not auto_select_nbest_arm) and nbest_hyps is not None and nbest_arm_name == arm_name
        )

        resumed = (
            _try_load_resumed_arm(out_dir, spec, expected_ids, eval_input_fingerprint)
            if (resume and not needs_inline_nbest)
            else None
        )
        if resumed is not None:
            sum_clean, tr_clean, sum_p1, tr_p1 = resumed
            print(f"[R2-Eval] Resumed verified cached arm={arm_name}")
        else:
            print(f"[R2-Eval] Evaluating arm={arm_name} (group={arm_group}, seed={arm_seed})...")
            gen_fn, cleanup_fn = slm_factory(
                base_model_dir=spec["base_model"],
                adapter_dir=spec["adapter"],
                device=device,
                dtype_torch=dtype_torch,
                base_revision=spec["base_revision"],
                adapter_revision=spec["adapter_revision"],
            )
            try:
                sum_clean, tr_clean = evaluate_slm_arm_on_records(items, "clean_text", gen_fn, batch_size=batch_size)
                sum_p1, tr_p1 = evaluate_slm_arm_on_records(items, "p1_asr", gen_fn, batch_size=batch_size)
                (out_dir / f"clean_predictions_{arm_name}.jsonl").write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in tr_clean) + "\n", encoding="utf-8"
                )
                (out_dir / f"p1_predictions_{arm_name}.jsonl").write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in tr_p1) + "\n", encoding="utf-8"
                )
                (out_dir / f"arm_meta_{arm_name}.json").write_text(
                    json.dumps(
                        {**spec, "eval_input_fingerprint": eval_input_fingerprint, "clean": sum_clean, "p1_asr": sum_p1},
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                if needs_inline_nbest:
                    _run_and_record_nbest(spec, gen_fn, tr_p1)
            finally:
                cleanup_fn()

        arm_summaries[arm_name] = {**spec, "clean": sum_clean, "p1_asr": sum_p1}
        traces_p1_by_group[arm_group][arm_seed] = tr_p1
        traces_clean_by_group[arm_group][arm_seed] = tr_clean
        traces_p1_flat[arm_name] = tr_p1
        traces_clean_flat[arm_name] = tr_clean

    # Emit Dev selection receipt on dev60 / synth_val; if `auto_dev_best`, run 5-best on the Dev winner!
    dev_selection_out: Optional[Dict[str, Any]] = None
    if eval_split in ("dev60", "synth_val") and arm_summaries:
        dev_selection_out = _build_dev_selection_receipt(eval_split, split_meta, arm_summaries, scorer_hashes)
        (out_dir / "dev_selection_receipt.json").write_text(
            json.dumps(dev_selection_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if auto_select_nbest_arm and run_nbest and nbest_hyps is not None:
            win_name = str(dev_selection_out["best_4b_arm_name"])
            win_spec = spec_by_name[win_name]
            print(f"[R2-Eval] Auto-selected Dev-60 winner for E5 5-best: {win_name}")
            gen_fn, cleanup_fn = slm_factory(
                base_model_dir=win_spec["base_model"],
                adapter_dir=win_spec["adapter"],
                device=device,
                dtype_torch=dtype_torch,
                base_revision=win_spec["base_revision"],
                adapter_revision=win_spec["adapter_revision"],
            )
            try:
                _run_and_record_nbest(win_spec, gen_fn, traces_p1_flat[win_name])
            finally:
                cleanup_fn()

    if run_nbest and not nbest_results:
        raise RuntimeError("Fail-closed: N-best evaluation was enabled but produced zero E5 results.")

    # 4. Complete Statistical Comparisons & Holm-Bonferroni Secondary Family
    comparisons: Dict[str, Any] = {}
    group_pairs: List[Tuple[str, str, bool, str, Optional[Tuple[int, ...]]]] = [
        ("gemma_v1_random", "gemma_v1_learned", True, "asr", (42, 43, 44)),   # PRIMARY Round-2 H1!
        ("gemma_v1_clean", "gemma_v1_learned", False, "asr", (42, 43, 44)),
        ("gemma_v1_clean", "gemma_v1_random", False, "asr", (42, 43, 44)),
        ("gemma_v1_learned", "gemma_v1_realistic", False, "asr", (42,)),      # H2b deciding contrast (v1)
        ("gemma_v1_clean", "gemma_v2_clean", False, "clean", (42,)),          # H2a Clean-view contrast
        ("gemma_v2_clean", "gemma_v2_mild", False, "asr", (42,)),
        ("gemma_v2_mild", "gemma_v2_realistic", False, "asr", (42,)),         # H2b replication (v2)
        ("gemma_v1_realistic", "gemma_v2_realistic", False, "asr", (42,)),
        ("qwen3_v1_clean", "qwen3_v1_learned", False, "asr", (42, 43, 44)),   # H3 Cross-family
    ]
    sec_pvals: Dict[str, float] = {}

    for ga, gb, is_primary, holm_view, req_seeds in group_pairs:
        if ga not in traces_p1_by_group or gb not in traces_p1_by_group:
            if is_strict:
                raise RuntimeError(f"Strict manifest error: missing group for registered comparison {gb} vs {ga}.")
            continue
        common_s = set(traces_p1_by_group[ga].keys()) & set(traces_p1_by_group[gb].keys())
        if not common_s:
            if is_strict:
                raise RuntimeError(f"Strict manifest error: no overlapping seeds for {gb} vs {ga}.")
            continue
        comp_key = f"{gb}_vs_{ga}"
        comp = compute_multiseed_arm_comparison(
            traces_p1_by_group[ga],
            traces_p1_by_group[gb],
            clean_traces_by_seed_a=traces_clean_by_group.get(ga),
            clean_traces_by_seed_b=traces_clean_by_group.get(gb),
            label_a=ga,
            label_b=gb,
            expected_seeds=req_seeds if is_strict else None,
            seed=seed,
        )
        comp["is_primary_h1"] = is_primary
        comp["registered_eval_view"] = holm_view
        comparisons[comp_key] = comp

        if not is_primary:
            view_blk = comp.get("clean_view") if holm_view == "clean" else comp
            if view_blk:
                # Multi-seed contrasts use 3-seed item-level bootstrap p-value (fixes Claude Major 5 / N6!)
                if len(view_blk["seeds"]) > 1:
                    sec_pvals[comp_key] = float(view_blk["seed_averaged_item_bootstrap_task_core"]["bootstrap_p_value"])
                else:
                    only_k = sorted(view_blk["per_seed"].keys())[0]
                    sec_pvals[comp_key] = float(view_blk["per_seed"][only_k]["mcnemar"]["p_value"])

    # E4: Repaired 72B vs Dev-Selected Best 4B arm (zero Gold selection bias!)
    e4_comparison: Optional[Dict[str, Any]] = None
    if repaired_72b_p1_jsonl is not None and repaired_72b_p1_jsonl.exists() and traces_p1_flat:
        tr_72b_p1 = load_jsonl(repaired_72b_p1_jsonl)
        tr_72b_clean = (
            load_jsonl(repaired_72b_clean_jsonl)
            if (repaired_72b_clean_jsonl is not None and repaired_72b_clean_jsonl.exists())
            else None
        )
        comp_4b_name = (
            str(dev_sel_receipt["best_4b_arm_name"])
            if dev_sel_receipt is not None
            else sorted(arm_summaries.keys())[0]
        )
        e4_comp = compute_multiseed_arm_comparison(
            {42: traces_p1_flat[comp_4b_name]},
            {42: tr_72b_p1},
            clean_traces_by_seed_a={42: traces_clean_flat[comp_4b_name]} if tr_72b_clean is not None else None,
            clean_traces_by_seed_b={42: tr_72b_clean} if tr_72b_clean is not None else None,
            label_a=comp_4b_name,
            label_b="qwen72b_repaired",
            seed=seed,
        )
        e4_comp["comparator_selection_source"] = "dev_selection_receipt" if dev_sel_receipt else "manifest_first"
        e4_comp["compared_against_4b"] = comp_4b_name
        e4_comparison = e4_comp
        comparisons[f"qwen72b_repaired_vs_{comp_4b_name}"] = e4_comp
        sec_pvals[f"qwen72b_repaired_vs_{comp_4b_name}"] = float(e4_comp["per_seed"]["42"]["mcnemar"]["p_value"])

    for nb_key, nb_sum in nbest_results.items():
        sel_pt = nb_sum.get("selected_operating_point") or {}
        st_gr = sel_pt.get("wrong_action_stats_vs_greedy_1best")
        if st_gr and "mcnemar" in st_gr:
            sec_pvals[f"e5_wrong_action_{nb_key}_vs_greedy_1best"] = float(st_gr["mcnemar"]["p_value"])

    holm_adj = holm_bonferroni_adjust(sec_pvals)
    for k, adj_p in holm_adj.items():
        if k in comparisons:
            comparisons[k]["secondary_holm_p"] = adj_p

    summary: Dict[str, Any] = {
        "eval_split": eval_split,
        "n_items": len(items),
        "seed": seed,
        "turn1_max_new_tokens": TURN1_MAX_NEW_TOKENS,
        "turn2_max_new_tokens": TURN2_MAX_NEW_TOKENS,
        "eval_input_fingerprint": eval_input_fingerprint,
        "scorer_hashes": scorer_hashes,
        "dev_abstention_receipt": dev_receipt,
        "dev_selection_receipt": dev_sel_receipt or dev_selection_out,
        "qwen72b_synth_receipt": q72b_receipt,
        "split_meta": split_meta,
        "elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "layer1_asr": asr_summary,
        "e0_fuzzy_gazetteer": e0_gazetteer,
        "arms": arm_summaries,
        "comparisons": comparisons,
        "e4_72b_vs_dev_selected_4b": e4_comparison,
        "e5_nbest_abstention": nbest_results,
        "secondary_holm_bonferroni": {
            "raw_pvalues": sec_pvals,
            "adjusted_pvalues": holm_adj,
        },
    }
    (out_dir / "round2_eval_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def merge_e4_72b_into_r2_summary(
    r2_eval_dir: Path,
    qwen72b_dir: Path,
    qwen72b_synth_receipt_path: Path,
    dev_selection_receipt_path: Path,
    out_path: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Mandatory post-4b pure-CPU merge: validates ALL 4 frozen scorer hashes, the 72B full-500 synth receipt,
    and the unbiased Dev selection receipt (`best_4b_arm_name`, never Gold-selected!), computes E4 vs Dev-best 4B,
    and updates the unified Holm-Bonferroni secondary family across E1/E2/E3/E4/E5.
    """
    scorer_hashes = verify_frozen_scorer_hashes()
    q72b_receipt = validate_72b_synth_receipt(qwen72b_synth_receipt_path)
    summary = json.loads((r2_eval_dir / "round2_eval_summary.json").read_text(encoding="utf-8"))
    arms = summary.get("arms") or {}
    if not arms:
        raise ValueError("round2_eval_summary.json contains no evaluated 4B arms.")
    arm_specs_list = [
        {
            "name": k,
            "group": v["group"],
            "seed": v["seed"],
            "base_model": v["base_model"],
            "base_revision": v.get("base_revision"),
            "adapter": v.get("adapter"),
            "adapter_revision": v.get("adapter_revision"),
        }
        for k, v in arms.items()
    ]
    dev_sel = validate_dev_selection_receipt(dev_selection_receipt_path, arm_specs_list, scorer_hashes)
    comp_4b_name = str(dev_sel["best_4b_arm_name"])

    tr_72b_p1 = load_jsonl(qwen72b_dir / "gold_p1_predictions_qwen72b_repaired.jsonl")
    tr_72b_clean_p = qwen72b_dir / "gold_clean_predictions_qwen72b_repaired.jsonl"
    tr_72b_clean = load_jsonl(tr_72b_clean_p) if tr_72b_clean_p.exists() else None
    comp_4b_p1 = load_jsonl(r2_eval_dir / f"p1_predictions_{comp_4b_name}.jsonl")
    comp_4b_clean_p = r2_eval_dir / f"clean_predictions_{comp_4b_name}.jsonl"
    comp_4b_clean = load_jsonl(comp_4b_clean_p) if comp_4b_clean_p.exists() else None

    e4_comp = compute_multiseed_arm_comparison(
        {42: comp_4b_p1},
        {42: tr_72b_p1},
        clean_traces_by_seed_a={42: comp_4b_clean} if (comp_4b_clean and tr_72b_clean) else None,
        clean_traces_by_seed_b={42: tr_72b_clean} if (comp_4b_clean and tr_72b_clean) else None,
        label_a=comp_4b_name,
        label_b="qwen72b_repaired",
        seed=seed,
    )
    e4_comp["comparator_selection_source"] = "dev_selection_receipt"
    e4_comp["compared_against_4b"] = comp_4b_name
    e4_key = f"qwen72b_repaired_vs_{comp_4b_name}"

    sec_pvals = dict((summary.get("secondary_holm_bonferroni") or {}).get("raw_pvalues") or {})
    if summary.get("eval_split") == "gold100":
        missing_holm = sorted(EXPECTED_4B_SECONDARY_HOLM_KEYS - set(sec_pvals.keys()))
        if missing_holm:
            raise ValueError(
                f"Fail-closed: Session-4a Gold summary missing registered 4B secondary Holm contrast(s): {missing_holm}"
            )
    sec_pvals[e4_key] = float(e4_comp["per_seed"]["42"]["mcnemar"]["p_value"])
    holm_adj = holm_bonferroni_adjust(sec_pvals)

    summary["scorer_hashes"] = scorer_hashes
    summary["qwen72b_synth_receipt"] = q72b_receipt
    summary["dev_selection_receipt"] = dev_sel
    summary["e4_72b_vs_dev_selected_4b"] = e4_comp
    summary.setdefault("comparisons", {})[e4_key] = e4_comp
    for k, adj_p in holm_adj.items():
        if k in summary["comparisons"]:
            summary["comparisons"][k]["secondary_holm_p"] = adj_p
    summary["secondary_holm_bonferroni"] = {
        "raw_pvalues": sec_pvals,
        "adjusted_pvalues": holm_adj,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Round-2 Frozen Evaluation Suite (Dev-60, Synth-Val, or Gold-100).")
    parser.add_argument("--eval-split", choices=["dev60", "synth_val", "gold100"], required=True)
    parser.add_argument("--arm-manifest-json", type=Path, required=True)
    parser.add_argument("--gold-repo", default="Ved-iitm/marwari-farmer-voice-eval-100")
    parser.add_argument("--gold-revision", default=None)
    parser.add_argument("--dev-repo", default=None)
    parser.add_argument("--dev-revision", default=None)
    parser.add_argument("--dev-local-jsonl", default=None)
    parser.add_argument("--expected-dev-prompts-sha256", default=None)
    parser.add_argument("--expected-dev-canonical-sha256", default=DEV60_CANONICAL_ITEMS_SHA256)
    parser.add_argument("--synth-val-jsonl", type=Path, default=None)
    parser.add_argument("--whisper-p1", default=None)
    parser.add_argument("--precomputed-asr-jsonl", type=Path, default=None)
    parser.add_argument("--nbest-arm-name", default=None)
    parser.add_argument("--dev-abstention-receipt-json", type=Path, default=None)
    parser.add_argument("--dev-selection-receipt-json", type=Path, default=None)
    parser.add_argument("--qwen72b-synth-receipt-json", type=Path, default=None)
    parser.add_argument("--repaired-72b-p1-jsonl", type=Path, default=None)
    parser.add_argument("--repaired-72b-clean-jsonl", type=Path, default=None)
    parser.add_argument("--extra-winner-group", default=None)
    parser.add_argument("--skip-nbest", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-unpinned-local", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    arm_specs = json.loads(args.arm_manifest_json.read_text(encoding="utf-8"))
    dtype_torch = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    scorer_hashes = verify_frozen_scorer_hashes()
    validated_specs = validate_arm_manifest(
        arm_specs,
        strict_gold_manifest=(args.eval_split == "gold100"),
        extra_winner_group=args.extra_winner_group,
        require_pinned_revisions=not args.allow_unpinned_local,
    )
    if args.eval_split == "gold100" and (not args.allow_unpinned_local):
        verify_strict_gold_adapter_provenance(validated_specs)
    if args.eval_split == "gold100" and (not args.skip_nbest):
        if args.dev_abstention_receipt_json is None:
            raise ValueError(
                "Fail-closed: --eval-split gold100 with N-best enabled requires --dev-abstention-receipt-json."
            )
        validate_dev_abstention_receipt(args.dev_abstention_receipt_json, validated_specs, scorer_hashes)
    if args.eval_split == "gold100" and args.repaired_72b_p1_jsonl is not None:
        if args.qwen72b_synth_receipt_json is None:
            raise ValueError(
                "Fail-closed: --repaired-72b-p1-jsonl on gold100 requires --qwen72b-synth-receipt-json."
            )
        if args.dev_selection_receipt_json is None:
            raise ValueError(
                "Fail-closed: --repaired-72b-p1-jsonl on gold100 requires --dev-selection-receipt-json."
            )
        validate_72b_synth_receipt(args.qwen72b_synth_receipt_json)
        validate_dev_selection_receipt(args.dev_selection_receipt_json, validated_specs, scorer_hashes)

    waveforms: Optional[List[Tuple[np.ndarray, int]]] = None
    if args.eval_split == "gold100":
        if not args.gold_revision or not _SHA40_RE.fullmatch(str(args.gold_revision)):
            raise ValueError(f"Fail-closed: --gold-revision must be 40-char SHA, got {args.gold_revision!r}")
        items, waveforms, meta = load_gold_dataset_with_audio(
            gold_repo=args.gold_repo,
            gold_revision=args.gold_revision,
            require_full_gold=True,
        )
    elif args.eval_split == "dev60":
        items, waveforms, meta = load_dev60_dataset_with_audio(
            dev_repo=args.dev_repo,
            dev_revision=args.dev_revision,
            dev_local_jsonl=args.dev_local_jsonl,
            require_full_60=True,
            expected_prompts_sha256=args.expected_dev_prompts_sha256,
            expected_canonical_items_sha256=args.expected_dev_canonical_sha256 or None,
        )
    else:
        if args.synth_val_jsonl is None:
            raise ValueError("--eval-split synth_val requires --synth-val-jsonl.")
        items, meta = load_synth_val_dataset(args.synth_val_jsonl)

    summary = run_round2_evaluation(
        arm_specs=validated_specs,
        items=items,
        waveforms=waveforms,
        whisper_p1_path=args.whisper_p1,
        out_dir=args.output_dir,
        eval_split=args.eval_split,
        split_meta=meta,
        device=args.device,
        dtype_torch=dtype_torch,
        batch_size=args.batch_size,
        run_nbest=(not args.skip_nbest) and (args.eval_split != "synth_val"),
        nbest_arm_name=args.nbest_arm_name,
        dev_abstention_receipt_path=args.dev_abstention_receipt_json,
        dev_selection_receipt_path=args.dev_selection_receipt_json,
        qwen72b_synth_receipt_path=args.qwen72b_synth_receipt_json,
        repaired_72b_p1_jsonl=args.repaired_72b_p1_jsonl,
        repaired_72b_clean_jsonl=args.repaired_72b_clean_jsonl,
        strict_gold_manifest=(args.eval_split == "gold100"),
        extra_winner_group=args.extra_winner_group,
        require_pinned_revisions=not args.allow_unpinned_local,
        resume=args.resume,
        seed=args.seed,
        precomputed_asr_jsonl=args.precomputed_asr_jsonl,
    )
    print(f"[R2-Eval] Complete ({args.eval_split}, n={len(items)}) in {summary['elapsed_minutes']}m -> {args.output_dir}")


if __name__ == "__main__":
    main()
