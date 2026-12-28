"""
Round-2b Post-Hoc Exploratory Replication Suite (Strictly Separated from Frozen Round-2 Release).

Evaluates ONLY the 7 new post-hoc Round-2b Gemma-3-4B adapters:
  - `gemma_v1_realistic_s43`, `gemma_v1_realistic_s44` (completes 3-seed Arm D)
  - `gemma_v2_realistic_s43`, `gemma_v2_realistic_s44` (completes 3-seed Arm F)
  - `gemma_v1_realistic_random_s42`, `s43`, `s44` (3-seed Arm D-random: matched ~17.9% CER
    uniform random Devanagari edits + identical 316 clarify relabels / identical train_targets_sha256)

Invariants enforced fail-closed:
  1. Verifies ALL FOUR frozen scorer SHA-256 hashes (`rewards.py`, `tools_mock.py`,
     `run_eval_suite.py`, `eval_sft.py`).
  2. Verifies authoritative SHA-256 digest of frozen Round-2 `round2_eval_summary.json`,
     bit-for-bit `eval_input_fingerprint` parity, AND 3-metric (`task_success_core`, `slot_f1_core`,
     `key_entity_acc`) trace agreement on BOTH `p1_predictions_*.jsonl` AND `clean_predictions_*.jsonl`
     across all 11 frozen baseline arms.
  3. Verifies strict 7-arm Round-2b manifest bindings (`name == f"{group}_s{seed}"`, zero baseline
     collisions) AND remote `artifacts/sft_metrics.json` + `artifacts/dataset_provenance.json`
     provenance (exact `846` steps, `selected_checkpoint_opt_step == 846`, `checkpoint_select == "final"`,
     pinned `model_revision`, LoRA/LR/BS hyperparameters, target hashes, AND pinned `train.jsonl` /
     `val.jsonl` byte SHA-256 digests; local adapter path shadowing rejected by default).
  4. Reports complete 3-seed means/SDs, paired item-level bootstrap 95% CIs, Clean-vs-ASR DiD,
     a strictly separated post-hoc 7-hypothesis Holm-Bonferroni family (`posthoc_exploratory_only=True`),
     AND an `s43_s44_only_sensitivity` check excluding the previously observed `s42` Gold draw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch

from src.evals.run_eval_suite import (
    evaluate_slm_arm_on_records,
    holm_bonferroni_adjust,
)
from src.evals.run_r2_eval import (
    PINNED_GEMMA_BASE,
    PINNED_GEMMA_REV,
    PINNED_P2_V1_REV,
    PINNED_R1_VAL_TARGETS_SHA256,
    _compute_eval_input_fingerprint,
    _make_slm_generator,
    _try_load_resumed_arm,
    compute_multiseed_arm_comparison,
    verify_frozen_scorer_hashes,
)
from src.slm.sft_gemma import load_jsonl, seed_everything

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

# Authoritative frozen Round-2 HF dataset commit OIDs & summary SHA-256 digests
PREREGISTERED_R2_DEV_OID = "925ce07ba4c9433cd921e22b842344663d7bb968"
PREREGISTERED_R2_GOLD_4A_OID = "407a4045c7cb4f09cf086016e1041ba038b9a9c7"
PREREGISTERED_R2_GOLD_COMBINED_4B_OID = "9e1511c85a39256ac53d69224f9d60d2fb87bcff"
PINNED_BASELINE_SUMMARY_SHA256: Dict[str, str] = {
    "dev60": "3bb60a1f83e7e992be0321c2fce30dd9cedcf0b025b8abd9883bda00ca96a8f7",
    "gold100": "38427c89e6f6c7b7febf11a1b5d4a7bc165884bc4a3b3cb42617ba92ae736803",
}

# Exact pinned git blob SHA-1 digests of ALL 22 frozen baseline trace files per split
# (retrieved directly from HF Hub tree metadata at commits 925ce07ba4c9 and 407a4045c7cb;
# cryptographically blocks per-item swapping that preserves aggregate means; Codex M1!).
PINNED_BASELINE_TRACE_GIT_BLOB_SHA1: Dict[str, Dict[str, str]] = {
    "dev60": {
        "clean_predictions_gemma_v1_clean_s42.jsonl": "8adf20bf3947ea3eab50895893e372ad42894e51",
        "clean_predictions_gemma_v1_clean_s43.jsonl": "233d1b780c57fa21d62c43385898b910a290ab5c",
        "clean_predictions_gemma_v1_clean_s44.jsonl": "b93068468b0cf45661714c76da4ac36a47796c6e",
        "clean_predictions_gemma_v1_learned_s42.jsonl": "3affa003a24d75314f86ae95302e3db7d672274b",
        "clean_predictions_gemma_v1_learned_s43.jsonl": "1cb152023c58ebcc489747487aeee58d003f8efd",
        "clean_predictions_gemma_v1_learned_s44.jsonl": "294ac95951d40a9117a4c9e688d815d5824f13de",
        "clean_predictions_gemma_v1_random_s42.jsonl": "4c8a8c83d7bff0a0c862b8742aceade0a3b9de3f",
        "clean_predictions_gemma_v1_random_s43.jsonl": "ab0788cad0f8a45947420bb1cf4beec5b6697853",
        "clean_predictions_gemma_v1_random_s44.jsonl": "0fb5218f798b715eae638831cee1e1b91f49f34f",
        "clean_predictions_gemma_v1_realistic_s42.jsonl": "d58ecae37a15c6d26e6643c82fb9920052543811",
        "clean_predictions_gemma_v2_realistic_s42.jsonl": "d60918a6fbee0662fa70b72ff5ab07ca4a992975",
        "p1_predictions_gemma_v1_clean_s42.jsonl": "f38c0babff3562c0c674a90b7c130619d01beaff",
        "p1_predictions_gemma_v1_clean_s43.jsonl": "7f948d8517fd9ecd24bf7e2b463811a156899820",
        "p1_predictions_gemma_v1_clean_s44.jsonl": "6167f80621b5b8babcab30cda034aaaeb1619297",
        "p1_predictions_gemma_v1_learned_s42.jsonl": "aecd1ce283a7d184121bd39e25d37e4e6f2ad8a7",
        "p1_predictions_gemma_v1_learned_s43.jsonl": "60429e85e082c35b659c2a76501575d27b842700",
        "p1_predictions_gemma_v1_learned_s44.jsonl": "a590dc9d82b276cbe638bfe9079ce84bca52a656",
        "p1_predictions_gemma_v1_random_s42.jsonl": "ec1dcd7ebb7581df58e89fe657b4451b44b34ba6",
        "p1_predictions_gemma_v1_random_s43.jsonl": "03b6c3fc070b5a4d7a0b6620d2dcd7d5a062c873",
        "p1_predictions_gemma_v1_random_s44.jsonl": "aa09cb61dc24e5b9face03e25f86fff44da55203",
        "p1_predictions_gemma_v1_realistic_s42.jsonl": "2d76b922e7f411f7ec305717baf9e9311535290a",
        "p1_predictions_gemma_v2_realistic_s42.jsonl": "9532a680f09a3f0514dca11bd79847bd634aedf8",
    },
    "gold100": {
        "clean_predictions_gemma_v1_clean_s42.jsonl": "eef5458287e5ea899726c4f96e834306fac3caed",
        "clean_predictions_gemma_v1_clean_s43.jsonl": "3c185e53fd06a9f40817e3d904af537fe454110f",
        "clean_predictions_gemma_v1_clean_s44.jsonl": "6ed565ef4ea2233e7d2ccb4563417bdc4a393f9e",
        "clean_predictions_gemma_v1_learned_s42.jsonl": "4e32e659b1518bc6da5b4f37d2eff8f9b5de1dd8",
        "clean_predictions_gemma_v1_learned_s43.jsonl": "60bda831ac269ff1642231dc7647cb2d499e71c4",
        "clean_predictions_gemma_v1_learned_s44.jsonl": "a611720d00c4acdcefc9999c81325f34092be222",
        "clean_predictions_gemma_v1_random_s42.jsonl": "aea6e818ec2e90a11d587cb0adcb01608bf6d9f9",
        "clean_predictions_gemma_v1_random_s43.jsonl": "1a05ea021579f08f7e5364a5effba558916c0936",
        "clean_predictions_gemma_v1_random_s44.jsonl": "09afca234c3cfe59046bc18a1f438111ef56a7e1",
        "clean_predictions_gemma_v1_realistic_s42.jsonl": "15402a06864e5262eb0471c39a4d945e23f1cd10",
        "clean_predictions_gemma_v2_realistic_s42.jsonl": "16e1bb17aa3bcab4ba45eb0390c10e498cac6f6d",
        "p1_predictions_gemma_v1_clean_s42.jsonl": "74f0cef42aef39fd924204cc1478267eb41091aa",
        "p1_predictions_gemma_v1_clean_s43.jsonl": "60a7227d5c749e48529839c18dbb731451510a63",
        "p1_predictions_gemma_v1_clean_s44.jsonl": "c27bf358b63b5ea3495a02a77c0b7e6dc952eb96",
        "p1_predictions_gemma_v1_learned_s42.jsonl": "6a592d3fda71671ec717feb6bb69fdede1d024ff",
        "p1_predictions_gemma_v1_learned_s43.jsonl": "63cd6c7889d11a503005bc8fdf0029a4564496a3",
        "p1_predictions_gemma_v1_learned_s44.jsonl": "c2c78c012d160f59b93f528e585c0838c1ecfb87",
        "p1_predictions_gemma_v1_random_s42.jsonl": "fc95d6a3f9b549e9d706cba03202bee0f5289a2e",
        "p1_predictions_gemma_v1_random_s43.jsonl": "2eb61268e3954730c5fa6733470852aef12f3bd1",
        "p1_predictions_gemma_v1_random_s44.jsonl": "1513ff7f3ae3d22c4e6ca2e321d8c8800c30e6e2",
        "p1_predictions_gemma_v1_realistic_s42.jsonl": "31fd3f217ef6530fb0c778d3b138fc2f735d778b",
        "p1_predictions_gemma_v2_realistic_s42.jsonl": "44c23a7170e0a5e7b99f2f89c73474d61acf8aa0",
    },
}


def _git_blob_sha1(raw: bytes) -> str:
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def verify_baseline_trace_blob_sha1(path: Path, eval_split: str, filename: str) -> None:
    """Cryptographically verify a frozen baseline prediction trace matches its pinned HF git blob SHA-1."""
    pinned_map = PINNED_BASELINE_TRACE_GIT_BLOB_SHA1.get(eval_split)
    if not pinned_map or filename not in pinned_map:
        raise ValueError(f"Missing pinned git blob SHA-1 entry for {eval_split}/{filename}")
    got = _git_blob_sha1(path.read_bytes())
    exp = pinned_map[filename]
    if got != exp:
        raise ValueError(
            f"Fail-closed: frozen baseline trace {eval_split}/{filename} git blob SHA-1 mismatch: "
            f"got {got}, expected {exp}!"
        )

PINNED_P2_V2_REV = "6e2257e1436bf20646cc557703d31617f07c1f7b"
PINNED_ARM_D_TRAIN_TARGETS_SHA256 = "46f5b57a63353c4a1a60ef9946a59061d059c300826416bf8eab0d9617f61091"
PINNED_ARM_F_TRAIN_TARGETS_SHA256 = "eff45c2d89a5b74235f76e8501c426dbac73c323525b38e8239514feefd23d34"
PINNED_P2_V2_VAL_TARGETS_SHA256 = "9d72632421c700702d088f366a327b0ff8c293f5c1af922c30f6b48f5537aa92"

# Exact pinned dataset file SHA-256s (binds `noisy_asr` input bytes, not just targets; Claude M1!)
PINNED_R2B_DATASET_FILE_SHA256: Dict[str, Tuple[str, str]] = {
    "gemma_v1_realistic": (
        "49a283aa5794104aa97dd9e2c2154d19e270cf9f3a95e5b0d673ffe58b0f0fc1",
        "8cd48fe39a714451db5997c8a8ca5d8895e6021ea1109497b312f3243a8cb734",
    ),
    "gemma_v2_realistic": (
        "3e4d9ff339ed3f10b7b62f7f8add67806324bc30e61a643e8e98080402265873",
        "78a1745fe465f024265be622e934b295ad4be47049257a25cd8bd5282e132d45",
    ),
    "gemma_v1_realistic_random": (
        "5082bb43ceb5cb77dae32e1184a159211d095e1083020726b14591fe27ee5f6f",
        "fcabbbcbb96d0037235d94e9e3f729e494788a799efb7cbc8fd912453f3def65",
    ),
}

EXPECTED_R2B_ARMS: Set[Tuple[str, int]] = {
    ("gemma_v1_realistic", 43),
    ("gemma_v1_realistic", 44),
    ("gemma_v2_realistic", 43),
    ("gemma_v2_realistic", 44),
    ("gemma_v1_realistic_random", 42),
    ("gemma_v1_realistic_random", 43),
    ("gemma_v1_realistic_random", 44),
}

REQUIRED_BASELINE_ARMS: Sequence[Tuple[str, str, int]] = (
    ("gemma_v1_clean_s42", "gemma_v1_clean", 42),
    ("gemma_v1_clean_s43", "gemma_v1_clean", 43),
    ("gemma_v1_clean_s44", "gemma_v1_clean", 44),
    ("gemma_v1_learned_s42", "gemma_v1_learned", 42),
    ("gemma_v1_learned_s43", "gemma_v1_learned", 43),
    ("gemma_v1_learned_s44", "gemma_v1_learned", 44),
    ("gemma_v1_random_s42", "gemma_v1_random", 42),
    ("gemma_v1_random_s43", "gemma_v1_random", 43),
    ("gemma_v1_random_s44", "gemma_v1_random", 44),
    ("gemma_v1_realistic_s42", "gemma_v1_realistic", 42),
    ("gemma_v2_realistic_s42", "gemma_v2_realistic", 42),
)
_BASELINE_ARM_NAMES: Set[str] = {a[0] for a in REQUIRED_BASELINE_ARMS}

R2B_POSTHOC_CONTRASTS: Sequence[Tuple[str, str, str]] = (
    ("gemma_v1_realistic_vs_gemma_v1_realistic_random", "gemma_v1_realistic_random", "gemma_v1_realistic"),
    ("gemma_v1_realistic_vs_gemma_v1_learned", "gemma_v1_learned", "gemma_v1_realistic"),
    ("gemma_v1_realistic_random_vs_gemma_v1_random", "gemma_v1_random", "gemma_v1_realistic_random"),
    ("gemma_v1_realistic_vs_gemma_v1_clean", "gemma_v1_clean", "gemma_v1_realistic"),
    ("gemma_v1_realistic_random_vs_gemma_v1_clean", "gemma_v1_clean", "gemma_v1_realistic_random"),
    ("gemma_v2_realistic_vs_gemma_v1_realistic", "gemma_v1_realistic", "gemma_v2_realistic"),
    ("gemma_v2_realistic_vs_gemma_v1_learned", "gemma_v1_learned", "gemma_v2_realistic"),
)

# Sensitivity subset excluding previously observed s42 Gold draw (Claude Minor)
R2B_S43_S44_SENSITIVITY_CONTRASTS: Sequence[Tuple[str, str, str]] = (
    ("s43_s44_v1_realistic_vs_v1_realistic_random", "gemma_v1_realistic_random", "gemma_v1_realistic"),
    ("s43_s44_v1_realistic_vs_v1_learned", "gemma_v1_learned", "gemma_v1_realistic"),
    ("s43_s44_v1_realistic_random_vs_v1_random", "gemma_v1_random", "gemma_v1_realistic_random"),
    ("s43_s44_v2_realistic_vs_v1_realistic", "gemma_v1_realistic", "gemma_v2_realistic"),
)


def validate_r2b_manifest(
    arm_specs: Sequence[Dict[str, Any]],
    require_pinned_revisions: bool = True,
) -> List[Dict[str, Any]]:
    """Fail-closed validation of the exact 7-arm post-hoc Round-2b manifest (enforces canonical name)."""
    if not isinstance(arm_specs, (list, tuple)) or not arm_specs:
        raise ValueError("Round-2b manifest must be a non-empty list.")

    seen_names: Set[str] = set()
    seen_group_seeds: Set[Tuple[str, int]] = set()
    seen_bindings: Set[Tuple[str, Optional[str]]] = set()
    normalized: List[Dict[str, Any]] = []

    for idx, spec in enumerate(arm_specs):
        if not isinstance(spec, dict):
            raise ValueError(f"arm_specs[{idx}] must be a dict.")
        name = str(spec.get("name") or "").strip()
        group = str(spec.get("group") or "").strip()
        raw_seed = spec.get("seed")
        if not name or not group or isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValueError(f"arm_specs[{idx}] requires valid name/group/int seed, got {spec!r}")
        expected_name = f"{group}_s{raw_seed}"
        if name != expected_name:
            raise ValueError(
                f"Round-2b manifest canonical name violation: got name={name!r}, expected {expected_name!r}!"
            )
        if name in _BASELINE_ARM_NAMES:
            raise ValueError(f"Round-2b manifest arm name collides with frozen baseline arm: {name!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate arm name in Round-2b manifest: {name!r}")
        if (group, raw_seed) in seen_group_seeds:
            raise ValueError(f"Duplicate (group, seed) in Round-2b manifest: {(group, raw_seed)!r}")
        seen_names.add(name)
        seen_group_seeds.add((group, raw_seed))

        base_model = str(spec.get("base_model") or "").strip()
        base_rev = str(spec.get("base_revision") or "").strip()
        adapter = str(spec.get("adapter") or "").strip()
        adapter_rev = str(spec.get("adapter_revision") or "").strip()

        if base_model != PINNED_GEMMA_BASE or base_rev != PINNED_GEMMA_REV:
            raise ValueError(
                f"Round-2b arm {name!r} must use {PINNED_GEMMA_BASE}@{PINNED_GEMMA_REV}, got {base_model}@{base_rev}."
            )
        if not adapter:
            raise ValueError(f"Round-2b arm {name!r} is missing mandatory LoRA 'adapter'.")
        if require_pinned_revisions and not _SHA40_RE.fullmatch(adapter_rev):
            raise ValueError(f"Round-2b arm {name!r} requires 40-char hex adapter_revision, got {adapter_rev!r}.")
        binding = (adapter, adapter_rev)
        if binding in seen_bindings:
            raise ValueError(f"Duplicate (adapter, adapter_revision) binding {binding!r} on arm {name!r}.")
        seen_bindings.add(binding)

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

    missing = sorted(EXPECTED_R2B_ARMS - seen_group_seeds)
    unexpected = sorted(seen_group_seeds - EXPECTED_R2B_ARMS)
    if missing or unexpected:
        raise ValueError(f"Round-2b manifest mismatch! missing={missing}, unexpected={unexpected}")
    return normalized


def verify_single_r2b_adapter_provenance(
    spec: Dict[str, Any],
    artifact_fetcher: Optional[Callable[[str, str, str], bytes]] = None,
    allow_local_adapter_paths: bool = False,
) -> Dict[str, Any]:
    """Fail-closed remote provenance check for ONE Round-2b adapter (reused by eval AND RESUME=1 skip)."""
    if artifact_fetcher is None:
        from huggingface_hub import hf_hub_download

        def _default_fetcher(adapter_repo: str, adapter_rev: str, filename: str) -> bytes:
            local_p = Path(adapter_repo)
            if local_p.exists():
                if not allow_local_adapter_paths:
                    raise ValueError(
                        f"Fail-closed: local path shadowing forbidden for production adapter {adapter_repo!r}!"
                    )
                for cand in (local_p / filename, local_p.parent / Path(filename).name, local_p / Path(filename).name):
                    if cand.exists():
                        return cand.read_bytes()
                raise FileNotFoundError(f"Missing {filename} for local adapter {adapter_repo}")
            dl = hf_hub_download(
                repo_id=adapter_repo,
                filename=filename,
                repo_type="model",
                revision=adapter_rev,
                force_download=True,
            )
            return Path(dl).read_bytes()

        artifact_fetcher = _default_fetcher

    expected_by_group: Dict[str, Tuple[str, str, str]] = {
        "gemma_v1_realistic": (
            f"{PINNED_P2_V1_REV}_arm_d",
            PINNED_ARM_D_TRAIN_TARGETS_SHA256,
            PINNED_R1_VAL_TARGETS_SHA256,
        ),
        "gemma_v1_realistic_random": (
            f"{PINNED_P2_V1_REV}_arm_d_random",
            PINNED_ARM_D_TRAIN_TARGETS_SHA256,
            PINNED_R1_VAL_TARGETS_SHA256,
        ),
        "gemma_v2_realistic": (
            f"{PINNED_P2_V2_REV}_arm_f",
            PINNED_ARM_F_TRAIN_TARGETS_SHA256,
            PINNED_P2_V2_VAL_TARGETS_SHA256,
        ),
    }
    name = str(spec["name"])
    group = str(spec["group"])
    seed = int(spec["seed"])
    if group not in expected_by_group:
        raise ValueError(f"Unknown Round-2b arm group {group!r} for {name!r}")
    raw_met = artifact_fetcher(str(spec["adapter"]), str(spec["adapter_revision"]), "artifacts/sft_metrics.json")
    raw_ds = artifact_fetcher(str(spec["adapter"]), str(spec["adapter_revision"]), "artifacts/dataset_provenance.json")
    m = json.loads(raw_met.decode("utf-8"))
    dp = json.loads(raw_ds.decode("utf-8"))

    exp_ds_rev, exp_tr_sha, exp_val_sha = expected_by_group[group]
    exp_tr_file_sha, exp_val_file_sha = PINNED_R2B_DATASET_FILE_SHA256[group]
    checks = [
        ("model_id", m.get("model_id"), PINNED_GEMMA_BASE),
        ("model_revision", m.get("model_revision"), PINNED_GEMMA_REV),
        ("seed", int(m.get("seed", -1)), seed),
        ("input_field", m.get("input_field"), "noisy_asr"),
        ("max_seq_len", int(m.get("max_seq_len", -1)), 1024),
        ("global_opt_steps", int(m.get("global_opt_steps", -1)), 846),
        ("selected_checkpoint_opt_step", int(m.get("selected_checkpoint_opt_step", -1)), 846),
        ("checkpoint_select", m.get("checkpoint_select"), "final"),
        ("batch_size", int(m.get("batch_size", -1)), 8),
        ("grad_accum", int(m.get("grad_accum", -1)), 2),
        ("epochs", int(m.get("epochs", -1)), 3),
        ("lora_r", int(m.get("lora_r", -1)), 32),
        ("lora_alpha", int(m.get("lora_alpha", -1)), 64),
        ("dropped_train_count", int(m.get("dropped_train_count", -1)), 0),
        ("dropped_val_count", int(m.get("dropped_val_count", -1)), 0),
        ("retained_train_dialogues", int(m.get("retained_train_dialogues", -1)), 4500),
        ("retained_val_dialogues", int(m.get("retained_val_dialogues", -1)), 500),
        ("dataset_revision", m.get("dataset_revision"), exp_ds_rev),
        ("train_targets_sha256", m.get("train_targets_sha256"), exp_tr_sha),
        ("val_targets_sha256", m.get("val_targets_sha256"), exp_val_sha),
        ("train_jsonl_sha256", dp.get("train_jsonl_sha256"), exp_tr_file_sha),
        ("val_jsonl_sha256", dp.get("val_jsonl_sha256"), exp_val_file_sha),
    ]
    errs = [f"{k}={got!r} != {exp!r}" for k, got, exp in checks if got != exp]
    if abs(float(m.get("lr", -1.0)) - 2e-4) > 1e-12:
        errs.append(f"lr={m.get('lr')!r} != 0.0002")
    if errs:
        raise ValueError(f"Round-2b provenance failure for {name}: " + "; ".join(errs))

    return {
        "group": group,
        "seed": seed,
        "dataset_revision": exp_ds_rev,
        "train_targets_sha256": exp_tr_sha,
        "val_targets_sha256": exp_val_sha,
        "train_jsonl_sha256": exp_tr_file_sha,
        "val_jsonl_sha256": exp_val_file_sha,
        "metrics_sha256": hashlib.sha256(raw_met).hexdigest(),
    }


def verify_r2b_adapter_provenance(
    arm_specs: Sequence[Dict[str, Any]],
    artifact_fetcher: Optional[Callable[[str, str, str], bytes]] = None,
    allow_local_adapter_paths: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Fail-closed remote provenance check across all 7 Round-2b arms (Codex M2, Claude M1).
    """
    verified: Dict[str, Dict[str, Any]] = {}
    for spec in arm_specs:
        verified[str(spec["name"])] = verify_single_r2b_adapter_provenance(
            spec,
            artifact_fetcher=artifact_fetcher,
            allow_local_adapter_paths=allow_local_adapter_paths,
        )
    return verified


def _verify_trace_matches_summary(
    traces: Sequence[Dict[str, Any]],
    summary_overall: Dict[str, Any],
    label: str,
) -> None:
    """Verify loaded per-item trace metrics match frozen summary across 3 independent metrics (Codex M1)."""
    n = float(len(traces))
    obs_task = sum(1 for r in traces if (r.get("breakdown_core") or {}).get("task_success")) / n
    obs_ent = sum(1 for r in traces if (r.get("breakdown_core") or {}).get("key_entities_match")) / n
    obs_f1 = sum(float((r.get("breakdown_core") or {}).get("slot_f1", 0.0)) for r in traces) / n

    for metric_k, obs_v in (
        ("task_success_core", obs_task),
        ("key_entity_acc", obs_ent),
        ("slot_f1_core", obs_f1),
    ):
        if metric_k in summary_overall:
            exp_v = float(summary_overall[metric_k])
            if abs(obs_v - exp_v) > 2e-4:
                raise ValueError(
                    f"Frozen baseline trace mismatch ({label} / {metric_k}): trace={obs_v:.4f} != summary={exp_v:.4f}"
                )


def _runtime_versions() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    for pkg in ("transformers", "peft", "datasets"):
        try:
            mod = __import__(pkg)
            out[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[pkg] = "unavailable"
    return out


def run_dev60_environment_parity_probe(
    asr_jsonl_path: Path,
    baseline_eval_dir: Path,
    device: str = "cuda",
    dtype_torch: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    seed: int = 42,
    verify_pinned_baseline_sha: bool = True,
    out_json_path: Optional[Path] = None,
    slm_factory: Callable[..., Tuple[Callable[..., List[str]], Callable[[], None]]] = _make_slm_generator,
) -> Dict[str, Any]:
    """
    Re-evaluate frozen `gemma_v1_realistic_s42@7d1e9ce8a8fb` on frozen Dev-60 BEFORE training
    to verify the new MI300X PyTorch environment matches Session 3b/4a cleanly (Claude M5).
    Checks BOTH aggregate task success (<=0.02) AND per-item task_success agreement (>=0.95),
    and writes `out_json_path` atomically ONLY on success.
    """
    seed_everything(seed)
    scorer_hashes = verify_frozen_scorer_hashes()
    summary_p = baseline_eval_dir / "round2_eval_summary.json"
    summary_bytes = summary_p.read_bytes()
    if verify_pinned_baseline_sha:
        got_sum_sha = hashlib.sha256(summary_bytes).hexdigest()
        if got_sum_sha != PINNED_BASELINE_SUMMARY_SHA256["dev60"]:
            raise ValueError(
                f"Dev-60 parity probe summary SHA mismatch: got {got_sum_sha}, expected {PINNED_BASELINE_SUMMARY_SHA256['dev60']}"
            )
    summary = json.loads(summary_bytes.decode("utf-8"))
    items = load_jsonl(asr_jsonl_path)
    fp = _compute_eval_input_fingerprint(items, scorer_hashes)
    if fp != summary.get("eval_input_fingerprint"):
        raise ValueError("Dev-60 parity probe: eval_input_fingerprint mismatch!")

    ref_p1_name = "p1_predictions_gemma_v1_realistic_s42.jsonl"
    ref_cl_name = "clean_predictions_gemma_v1_realistic_s42.jsonl"
    ref_p1_p = baseline_eval_dir / ref_p1_name
    ref_cl_p = baseline_eval_dir / ref_cl_name
    if verify_pinned_baseline_sha:
        verify_baseline_trace_blob_sha1(ref_p1_p, "dev60", ref_p1_name)
        verify_baseline_trace_blob_sha1(ref_cl_p, "dev60", ref_cl_name)
    ref_p1_tr = load_jsonl(ref_p1_p)
    ref_cl_tr = load_jsonl(ref_cl_p)
    ref_arm = summary["arms"]["gemma_v1_realistic_s42"]
    exp_p1 = float(ref_arm["p1_asr"]["overall"]["task_success_core"])
    exp_cl = float(ref_arm["clean"]["overall"]["task_success_core"])

    gen_fn, cleanup_fn = slm_factory(
        base_model_dir=ref_arm["base_model"],
        adapter_dir=ref_arm["adapter"],
        device=device,
        dtype_torch=dtype_torch,
        base_revision=ref_arm["base_revision"],
        adapter_revision=ref_arm["adapter_revision"],
    )
    try:
        sum_cl, tr_cl = evaluate_slm_arm_on_records(items, "clean_text", gen_fn, batch_size=batch_size)
        sum_p1, tr_p1 = evaluate_slm_arm_on_records(items, "p1_asr", gen_fn, batch_size=batch_size)
    finally:
        cleanup_fn()

    obs_p1 = float(sum_p1["overall"]["task_success_core"])
    obs_cl = float(sum_cl["overall"]["task_success_core"])
    n_it = max(1, len(items))
    p1_disagree = sum(
        1
        for r_ref, r_obs in zip(ref_p1_tr, tr_p1)
        if bool((r_ref.get("breakdown_core") or {}).get("task_success"))
        != bool((r_obs.get("breakdown_core") or {}).get("task_success"))
    )
    cl_disagree = sum(
        1
        for r_ref, r_obs in zip(ref_cl_tr, tr_cl)
        if bool((r_ref.get("breakdown_core") or {}).get("task_success"))
        != bool((r_obs.get("breakdown_core") or {}).get("task_success"))
    )
    p1_match_rate = 1.0 - (p1_disagree / float(n_it))
    cl_match_rate = 1.0 - (cl_disagree / float(n_it))
    if (
        abs(obs_p1 - exp_p1) > 0.02
        or abs(obs_cl - exp_cl) > 0.02
        or p1_match_rate < 0.95
        or cl_match_rate < 0.95
    ):
        raise RuntimeError(
            f"Fail-closed Dev-60 environment parity probe FAILED for gemma_v1_realistic_s42: "
            f"obs_p1={obs_p1:.4f} (exp {exp_p1:.4f}, item_match={p1_match_rate:.4f}, disagree={p1_disagree}/{n_it}), "
            f"obs_cl={obs_cl:.4f} (exp {exp_cl:.4f}, item_match={cl_match_rate:.4f}, disagree={cl_disagree}/{n_it})"
        )
    res = {
        "arm": "gemma_v1_realistic_s42",
        "n_items": len(items),
        "expected_p1_task": exp_p1,
        "observed_p1_task": obs_p1,
        "expected_clean_task": exp_cl,
        "observed_clean_task": obs_cl,
        "p1_item_match_rate": round(p1_match_rate, 4),
        "clean_item_match_rate": round(cl_match_rate, 4),
        "p1_item_disagreements": p1_disagree,
        "clean_item_disagreements": cl_disagree,
        "parity_passed": True,
        "runtime_versions": _runtime_versions(),
    }
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_json_path.with_suffix(out_json_path.suffix + ".tmp")
        tmp_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_json_path)
    return res


def run_r2b_posthoc_eval(
    arm_specs: Sequence[Dict[str, Any]],
    asr_jsonl_path: Path,
    baseline_eval_dir: Path,
    out_dir: Path,
    eval_split: str = "gold100",
    device: str = "cuda",
    dtype_torch: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    seed: int = 42,
    resume: bool = False,
    require_pinned_revisions: bool = True,
    verify_provenance: bool = True,
    verify_pinned_baseline_sha: bool = True,
    artifact_fetcher: Optional[Callable[[str, str, str], bytes]] = None,
    slm_factory: Callable[..., Tuple[Callable[..., List[str]], Callable[[], None]]] = _make_slm_generator,
) -> Dict[str, Any]:
    """
    Evaluate the 7 new Round-2b adapters on frozen ASR transcripts and merge with frozen Round-2
    baseline prediction traces into a strictly separated post-hoc exploratory replication report.
    """
    seed_everything(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    scorer_hashes = verify_frozen_scorer_hashes()
    validated_specs = validate_r2b_manifest(arm_specs, require_pinned_revisions=require_pinned_revisions)
    provenance_map = (
        verify_r2b_adapter_provenance(validated_specs, artifact_fetcher=artifact_fetcher)
        if verify_provenance
        else {}
    )

    baseline_summary_p = baseline_eval_dir / "round2_eval_summary.json"
    if not baseline_summary_p.exists():
        raise FileNotFoundError(f"Missing frozen baseline summary: {baseline_summary_p}")
    baseline_summary_bytes = baseline_summary_p.read_bytes()
    baseline_summary_sha = hashlib.sha256(baseline_summary_bytes).hexdigest()
    if verify_pinned_baseline_sha and eval_split in PINNED_BASELINE_SUMMARY_SHA256:
        exp_bs_sha = PINNED_BASELINE_SUMMARY_SHA256[eval_split]
        if baseline_summary_sha != exp_bs_sha:
            raise ValueError(
                f"Fail-closed: frozen baseline {eval_split} summary SHA-256 mismatch: "
                f"got {baseline_summary_sha}, expected {exp_bs_sha}!"
            )

    baseline_summary = json.loads(baseline_summary_bytes.decode("utf-8"))
    if baseline_summary.get("eval_split") != eval_split:
        raise ValueError(
            f"Baseline summary eval_split={baseline_summary.get('eval_split')!r} != requested {eval_split!r}."
        )
    if baseline_summary.get("scorer_hashes") != scorer_hashes:
        raise ValueError("Baseline summary scorer_hashes do not match frozen local scorer hashes.")

    items = load_jsonl(asr_jsonl_path)
    if len(items) != int(baseline_summary["n_items"]):
        raise ValueError(
            f"ASR JSONL count ({len(items)}) != baseline summary n_items ({baseline_summary['n_items']})."
        )
    eval_input_fingerprint = _compute_eval_input_fingerprint(items, scorer_hashes)
    if eval_input_fingerprint != baseline_summary.get("eval_input_fingerprint"):
        raise ValueError(
            f"Fail-closed: ASR/item eval_input_fingerprint mismatch! "
            f"computed={eval_input_fingerprint}, baseline={baseline_summary.get('eval_input_fingerprint')}"
        )

    expected_ids = [str(it["id"]) for it in items]

    # 1. Load & verify all 11 frozen baseline traces (both P1 and Clean, 3-metric match!)
    traces_p1_by_group: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    traces_clean_by_group: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    arm_summaries: Dict[str, Any] = {}

    for arm_name, arm_group, arm_seed in REQUIRED_BASELINE_ARMS:
        if arm_name not in (baseline_summary.get("arms") or {}):
            raise ValueError(f"Frozen baseline summary missing required arm {arm_name!r}.")
        p1_fn = f"p1_predictions_{arm_name}.jsonl"
        cl_fn = f"clean_predictions_{arm_name}.jsonl"
        p1_p = baseline_eval_dir / p1_fn
        cl_p = baseline_eval_dir / cl_fn
        if not p1_p.exists() or not cl_p.exists():
            raise FileNotFoundError(f"Missing frozen baseline prediction traces for {arm_name}: {p1_p}, {cl_p}")
        if verify_pinned_baseline_sha and eval_split in PINNED_BASELINE_TRACE_GIT_BLOB_SHA1:
            verify_baseline_trace_blob_sha1(p1_p, eval_split, p1_fn)
            verify_baseline_trace_blob_sha1(cl_p, eval_split, cl_fn)
        tr_p1 = load_jsonl(p1_p)
        tr_cl = load_jsonl(cl_p)
        if [str(r.get("id")) for r in tr_p1] != expected_ids:
            raise ValueError(f"Baseline P1 trace IDs misaligned for {arm_name}!")
        if [str(r.get("id")) for r in tr_cl] != expected_ids:
            raise ValueError(f"Baseline Clean trace IDs misaligned for {arm_name}!")
        _verify_trace_matches_summary(tr_p1, baseline_summary["arms"][arm_name]["p1_asr"]["overall"], f"p1:{arm_name}")
        _verify_trace_matches_summary(tr_cl, baseline_summary["arms"][arm_name]["clean"]["overall"], f"clean:{arm_name}")

        traces_p1_by_group[arm_group][arm_seed] = tr_p1
        traces_clean_by_group[arm_group][arm_seed] = tr_cl
        arm_summaries[arm_name] = {**baseline_summary["arms"][arm_name], "source": "frozen_round2"}

    # 2. Evaluate the 7 new Round-2b adapters on identical clean_text & p1_asr views
    new_arm_summaries: Dict[str, Any] = {}
    for spec in validated_specs:
        arm_name = spec["name"]
        arm_group = spec["group"]
        arm_seed = spec["seed"]
        resumed = _try_load_resumed_arm(out_dir, spec, expected_ids, eval_input_fingerprint) if resume else None
        if resumed is not None:
            sum_clean, tr_clean, sum_p1, tr_p1 = resumed
            print(f"[R2b-PostHoc] Resumed verified cached arm={arm_name}")
        else:
            print(f"[R2b-PostHoc] Evaluating arm={arm_name} (group={arm_group}, seed={arm_seed})...")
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
                        {
                            **spec,
                            "eval_input_fingerprint": eval_input_fingerprint,
                            "clean": sum_clean,
                            "p1_asr": sum_p1,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            finally:
                cleanup_fn()

        entry = {**spec, "clean": sum_clean, "p1_asr": sum_p1, "source": "round2b_posthoc"}
        new_arm_summaries[arm_name] = entry
        arm_summaries[arm_name] = entry
        traces_p1_by_group[arm_group][arm_seed] = tr_p1
        traces_clean_by_group[arm_group][arm_seed] = tr_clean

    # 3. Complete 3-seed post-hoc comparisons + separated Holm-Bonferroni family + s43/s44-only sensitivity
    comparisons: Dict[str, Any] = {}
    raw_pvals: Dict[str, float] = {}
    for comp_key, grp_a, grp_b in R2B_POSTHOC_CONTRASTS:
        comp = compute_multiseed_arm_comparison(
            traces_p1_by_group[grp_a],
            traces_p1_by_group[grp_b],
            clean_traces_by_seed_a=traces_clean_by_group[grp_a],
            clean_traces_by_seed_b=traces_clean_by_group[grp_b],
            label_a=grp_a,
            label_b=grp_b,
            expected_seeds=(42, 43, 44),
            seed=seed,
        )
        comparisons[comp_key] = comp
        raw_pvals[comp_key] = float(comp["seed_averaged_item_bootstrap_task_core"]["bootstrap_p_value"])

    holm_adj = holm_bonferroni_adjust(raw_pvals)
    for k, adj_p in holm_adj.items():
        comparisons[k]["posthoc_holm_p"] = adj_p

    s43_s44_sensitivity: Dict[str, Any] = {}
    for skey, grp_a, grp_b in R2B_S43_S44_SENSITIVITY_CONTRASTS:
        s43_s44_sensitivity[skey] = compute_multiseed_arm_comparison(
            {s: traces_p1_by_group[grp_a][s] for s in (43, 44)},
            {s: traces_p1_by_group[grp_b][s] for s in (43, 44)},
            clean_traces_by_seed_a={s: traces_clean_by_group[grp_a][s] for s in (43, 44)},
            clean_traces_by_seed_b={s: traces_clean_by_group[grp_b][s] for s in (43, 44)},
            label_a=f"{grp_a}_s43_44",
            label_b=f"{grp_b}_s43_44",
            expected_seeds=(43, 44),
            seed=seed,
        )

    group_overview: Dict[str, Any] = {}
    for grp in (
        "gemma_v1_clean",
        "gemma_v1_learned",
        "gemma_v1_random",
        "gemma_v1_realistic",
        "gemma_v1_realistic_random",
        "gemma_v2_realistic",
    ):
        p1_vals = [float(arm_summaries[f"{grp}_s{s}"]["p1_asr"]["overall"]["task_success_core"]) for s in (42, 43, 44)]
        cl_vals = [float(arm_summaries[f"{grp}_s{s}"]["clean"]["overall"]["task_success_core"]) for s in (42, 43, 44)]
        ent_vals = [float(arm_summaries[f"{grp}_s{s}"]["p1_asr"]["overall"]["key_entity_acc"]) for s in (42, 43, 44)]
        f1_vals = [float(arm_summaries[f"{grp}_s{s}"]["p1_asr"]["overall"]["slot_f1_core"]) for s in (42, 43, 44)]
        mean_p1 = sum(p1_vals) / 3.0
        sd_p1 = (sum((x - mean_p1) ** 2 for x in p1_vals) / 2.0) ** 0.5
        mean_cl = sum(cl_vals) / 3.0
        sd_cl = (sum((x - mean_cl) ** 2 for x in cl_vals) / 2.0) ** 0.5
        group_overview[grp] = {
            "seeds": [42, 43, 44],
            "p1_task_per_seed": [round(x, 4) for x in p1_vals],
            "p1_task_mean": round(mean_p1, 4),
            "p1_task_sd": round(sd_p1, 4),
            "p1_key_entity_mean": round(sum(ent_vals) / 3.0, 4),
            "p1_slot_f1_mean": round(sum(f1_vals) / 3.0, 4),
            "clean_task_per_seed": [round(x, 4) for x in cl_vals],
            "clean_task_mean": round(mean_cl, 4),
            "clean_task_sd": round(sd_cl, 4),
        }

    summary = {
        "schema_version": "r2b_posthoc_exploratory_replication_v1",
        "study_phase": "round2b_posthoc_exploratory_replication",
        "posthoc_exploratory_only": True,
        "preregistered_round2_dev_oid": PREREGISTERED_R2_DEV_OID,
        "preregistered_round2_gold_4a_oid": PREREGISTERED_R2_GOLD_4A_OID,
        "preregistered_round2_combined_4b_oid": PREREGISTERED_R2_GOLD_COMBINED_4B_OID,
        "baseline_summary_sha256": baseline_summary_sha,
        "eval_split": eval_split,
        "n_items": len(items),
        "batch_size": batch_size,
        "dtype": str(dtype_torch),
        "seed": seed,
        "runtime_versions": _runtime_versions(),
        "eval_input_fingerprint": eval_input_fingerprint,
        "scorer_hashes": scorer_hashes,
        "elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "new_arm_provenance": provenance_map,
        "new_arms": new_arm_summaries,
        "all_3seed_groups": group_overview,
        "posthoc_comparisons": comparisons,
        "s43_s44_only_sensitivity": s43_s44_sensitivity,
        "posthoc_holm_bonferroni": {
            "raw_pvalues": raw_pvals,
            "adjusted_pvalues": holm_adj,
        },
    }
    (out_dir / f"round2b_posthoc_{eval_split}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Round-2b Post-Hoc Exploratory Replication 3-Seed Evaluation.")
    parser.add_argument("--eval-split", choices=["dev60", "gold100"], required=True)
    parser.add_argument("--arm-manifest-json", type=Path, default=None)
    parser.add_argument("--asr-jsonl", type=Path, required=True)
    parser.add_argument("--baseline-eval-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dev60-parity-probe-only", action="store_true")
    parser.add_argument("--dev60-parity-probe-out", type=Path, default=None)
    args = parser.parse_args(argv)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if args.dev60_parity_probe_only:
        res = run_dev60_environment_parity_probe(
            asr_jsonl_path=args.asr_jsonl,
            baseline_eval_dir=args.baseline_eval_dir,
            device=args.device,
            dtype_torch=dtype_map[args.dtype],
            batch_size=args.batch_size,
            seed=args.seed,
            out_json_path=args.dev60_parity_probe_out,
        )
        print(json.dumps(res, indent=2))
        return

    if args.arm_manifest_json is None or args.output_dir is None:
        raise SystemExit("--arm-manifest-json and --output-dir are required unless --dev60-parity-probe-only is set.")
    arm_specs = json.loads(args.arm_manifest_json.read_text(encoding="utf-8"))
    summary = run_r2b_posthoc_eval(
        arm_specs=arm_specs,
        asr_jsonl_path=args.asr_jsonl,
        baseline_eval_dir=args.baseline_eval_dir,
        out_dir=args.output_dir,
        eval_split=args.eval_split,
        device=args.device,
        dtype_torch=dtype_map[args.dtype],
        batch_size=args.batch_size,
        seed=args.seed,
        resume=args.resume,
    )
    print(
        f"[R2b-PostHoc] Complete ({args.eval_split}, n={summary['n_items']}) in {summary['elapsed_minutes']}m -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
