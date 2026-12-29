"""
Round-2c Post-Hoc Mechanism & Cross-Family Closer (Strictly Separated from Frozen Round-2 & Round-2b).

Evaluates:
  1. 6 new post-hoc adapters (3 seeds each: s42, s43, s44):
     - `gemma_v1_realistic_norelabel_s{42,43,44}`: Gemma-3-4B on P2 v1 + VAANI-matched ~17.5% CER
       with ZERO clarify relabels (`max_relabel_frac=0.0`, `846` steps, `max_seq_len=1024`).
       Replaces Arm D's 316 entity-destroyed `clarify` rows with recoverable VAANI retries while
       keeping all 4,184/4,500 non-relabelled training rows bit-for-bit identical to Arm D
       (NS-CER 17.88% -> 17.48%; paired parity report emitted in Stage 1). Estimates the bundled
       effect of Arm D's 316 entity-destroyed clarify rows vs recoverable high-CER noise.
     - `qwen3_v1_realistic_s{42,43,44}`: Qwen3-4B on exact Arm D (`~17.9%` CER + 316 relabels,
       `1,527` per-turn steps across `8,144` retained examples, `max_seq_len=1280`). Tests cross-family
       replication vs `qwen3_v1_learned` (`1,587` steps) and `qwen3_v1_clean` (`1,587` steps);
       Qwen3-vs-Gemma comparison (`1,527` vs `846` steps, `1280` vs `1024` tokens) is descriptive.
  2. E5 Whisper 5-Best Selective Abstention across all 3 pinned Arm D Gemma seeds
     (`gemma_v1_realistic_s{42,43,44}`) using the ALREADY-FROZEN Dev-60 & Gold-100 5-best hypotheses
     (`asr_transcripts_and_nbest.jsonl`, zero Whisper re-decoding):
     - On `dev60`: sweeps `DEFAULT_ABSTENTION_THRESHOLDS`, selects pooled Arm D `theta*_dev_arm_d`
       at >=80% valid coverage (recording `coverage_gate_met`), and writes `r2c_dev_abstention_receipt.json`.
     - On `gold100`: runs the SLM ONCE per seed (memoized across thresholds), evaluates ONLY frozen
       Round-2 `theta*=0.75` and Dev-60 frozen `theta*_dev_arm_d` (deduplicated if equal), and keeps
       `risk_coverage_curve=None` (zero Gold threshold tuning).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch

from src.evals.nbest_abstention import (
    DEFAULT_ABSTENTION_THRESHOLDS,
    _validate_nbest_not_collapsed,
    evaluate_nbest_slm_and_abstention,
)
from src.evals.run_eval_suite import (
    evaluate_slm_arm_on_records,
    holm_bonferroni_adjust,
)
from src.evals.run_r2_eval import (
    PINNED_GEMMA_BASE,
    PINNED_GEMMA_REV,
    PINNED_P2_V1_REV,
    PINNED_QWEN3_BASE,
    PINNED_QWEN3_REV,
    PINNED_R1_TRAIN_TARGETS_SHA256,
    PINNED_R1_VAL_TARGETS_SHA256,
    _compute_eval_input_fingerprint,
    _make_slm_generator,
    _try_load_resumed_arm,
    compute_multiseed_arm_comparison,
    verify_frozen_scorer_hashes,
)
from src.evals.run_r2b_posthoc import (
    PINNED_ARM_D_TRAIN_TARGETS_SHA256,
    PINNED_BASELINE_SUMMARY_SHA256 as PINNED_R2_SUMMARY_SHA256,
    PREREGISTERED_R2_DEV_OID,
    PREREGISTERED_R2_GOLD_4A_OID,
    PREREGISTERED_R2_GOLD_COMBINED_4B_OID,
    _git_blob_sha1,
    _runtime_versions,
    _verify_trace_matches_summary,
)
from src.slm.sft_gemma import load_jsonl, seed_everything

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")

# Immutable Round-2b post-hoc HF commit & summary SHA-256s
POSTHOC_R2B_OID = "e0f4ea0381426bdb03adf9c87d588d233a0e528a"
POSTHOC_R2B_PREFIX = "posthoc_r2b/r2b_posthoc_20261228_873bc1c/"
PINNED_R2B_SUMMARY_SHA256: Dict[str, str] = {
    "dev60": "cfb69ff4f451307301f40c7621d98cc4521ccdcc39bcea295d44b77fd727367d",
    "gold100": "3d6f7f9b18e11d636c3fd1ad8279a0e10b0fc4adee4ec3ef32703aa71ff198e5",
}

# Pinned dataset byte SHA-256s for Round-2c
PINNED_R2C_DATASET_FILE_SHA256: Dict[str, Tuple[str, str]] = {
    "gemma_v1_realistic_norelabel": (
        "6921360cd145689bc49bd2e67d30460449b7c24de09cc17723d1260780b86b64",
        "8cd48fe39a714451db5997c8a8ca5d8895e6021ea1109497b312f3243a8cb734",
    ),
    "qwen3_v1_realistic": (
        "49a283aa5794104aa97dd9e2c2154d19e270cf9f3a95e5b0d673ffe58b0f0fc1",
        "8cd48fe39a714451db5997c8a8ca5d8895e6021ea1109497b312f3243a8cb734",
    ),
}

# Exact pinned Arm D adapters (from Round-2 s42 & Round-2b s43/s44) for E5 Whisper 5-best
PINNED_ARM_D_ADAPTERS: Sequence[Dict[str, Any]] = (
    {
        "name": "gemma_v1_realistic_s42",
        "group": "gemma_v1_realistic",
        "seed": 42,
        "base_model": PINNED_GEMMA_BASE,
        "base_revision": PINNED_GEMMA_REV,
        "adapter": "Ved-iitm/r2-gemma3-4b-v1-realistic-s42",
        "adapter_revision": "7d1e9ce8a8fb3ae22dac4fc158687b35ed0f2941",
    },
    {
        "name": "gemma_v1_realistic_s43",
        "group": "gemma_v1_realistic",
        "seed": 43,
        "base_model": PINNED_GEMMA_BASE,
        "base_revision": PINNED_GEMMA_REV,
        "adapter": "Ved-iitm/r2-gemma3-4b-v1-realistic-s43",
        "adapter_revision": "9b72bde0d61dbb00e3b122c2cf05bad1cde49262",
    },
    {
        "name": "gemma_v1_realistic_s44",
        "group": "gemma_v1_realistic",
        "seed": 44,
        "base_model": PINNED_GEMMA_BASE,
        "base_revision": PINNED_GEMMA_REV,
        "adapter": "Ved-iitm/r2-gemma3-4b-v1-realistic-s44",
        "adapter_revision": "e44910b2733a77ed48aa57d6c782c4c58de8f119",
    },
)

PINNED_R2_FROZEN_THETA = 0.75
PINNED_R2_DEV60_FINGERPRINT = "4a86d221a85907ebc3c5968474d5be467d38af0d3929f748c7be315cc1128bdc"

# All 74 pinned HF git blob SHA-1s (36 baseline traces + 1 asr_transcripts_and_nbest.jsonl per split)
PINNED_R2C_BASELINE_BLOB_SHA1: Dict[str, Dict[str, str]] = {
    "dev60": {
        "asr_transcripts_and_nbest.jsonl": "dbd8209a3eca707ba1f95ba7e0fcc06de7a3b35f",
        # Round-2 (@925ce07ba4c9)
        "clean_predictions_gemma_v1_clean_s42.jsonl": "8adf20bf3947ea3eab50895893e372ad42894e51",
        "clean_predictions_gemma_v1_clean_s43.jsonl": "233d1b780c57fa21d62c43385898b910a290ab5c",
        "clean_predictions_gemma_v1_clean_s44.jsonl": "b93068468b0cf45661714c76da4ac36a47796c6e",
        "clean_predictions_gemma_v1_learned_s42.jsonl": "3affa003a24d75314f86ae95302e3db7d672274b",
        "clean_predictions_gemma_v1_learned_s43.jsonl": "1cb152023c58ebcc489747487aeee58d003f8efd",
        "clean_predictions_gemma_v1_learned_s44.jsonl": "294ac95951d40a9117a4c9e688d815d5824f13de",
        "clean_predictions_gemma_v1_realistic_s42.jsonl": "d58ecae37a15c6d26e6643c82fb9920052543811",
        "clean_predictions_qwen3_v1_clean_s42.jsonl": "22d106fc637a9599c84b48796f7607079795daa6",
        "clean_predictions_qwen3_v1_clean_s43.jsonl": "d6e0cd95f679d32fe54fc0b11357706f1b45f71f",
        "clean_predictions_qwen3_v1_clean_s44.jsonl": "2d0c749f1acfacea45a8a15f783f8d7fc16dbfe9",
        "clean_predictions_qwen3_v1_learned_s42.jsonl": "6fa7b9ad4c511413427324d176d7266a97c1db9d",
        "clean_predictions_qwen3_v1_learned_s43.jsonl": "64e5bc442bad1ed9fb9074cae12f2746f9a9ce9d",
        "clean_predictions_qwen3_v1_learned_s44.jsonl": "b3400cd1ae3eb34382a2b6eda78d7f2c01520518",
        "p1_predictions_gemma_v1_clean_s42.jsonl": "f38c0babff3562c0c674a90b7c130619d01beaff",
        "p1_predictions_gemma_v1_clean_s43.jsonl": "7f948d8517fd9ecd24bf7e2b463811a156899820",
        "p1_predictions_gemma_v1_clean_s44.jsonl": "6167f80621b5b8babcab30cda034aaaeb1619297",
        "p1_predictions_gemma_v1_learned_s42.jsonl": "aecd1ce283a7d184121bd39e25d37e4e6f2ad8a7",
        "p1_predictions_gemma_v1_learned_s43.jsonl": "60429e85e082c35b659c2a76501575d27b842700",
        "p1_predictions_gemma_v1_learned_s44.jsonl": "a590dc9d82b276cbe638bfe9079ce84bca52a656",
        "p1_predictions_gemma_v1_realistic_s42.jsonl": "2d76b922e7f411f7ec305717baf9e9311535290a",
        "p1_predictions_qwen3_v1_clean_s42.jsonl": "3cee32f9f7120af084620140ac87b82896785de2",
        "p1_predictions_qwen3_v1_clean_s43.jsonl": "9e5cbc93501526648d16febce6b56ae9eed24c90",
        "p1_predictions_qwen3_v1_clean_s44.jsonl": "3519ad94a5932fbeef0eb8e64484a8827524ae2c",
        "p1_predictions_qwen3_v1_learned_s42.jsonl": "cd44a91853543d818d7bc4a6915498e088891089",
        "p1_predictions_qwen3_v1_learned_s43.jsonl": "37415938ac0bf9f176a6dcc5feb04d84db608729",
        "p1_predictions_qwen3_v1_learned_s44.jsonl": "c3351c92e72e420a38425ab3ec34776c61e563e3",
        # Round-2b (@e0f4ea038142)
        "clean_predictions_gemma_v1_realistic_s43.jsonl": "66797a7383b5d2bec6cfbd3f6a05a259bcd1bbc0",
        "clean_predictions_gemma_v1_realistic_s44.jsonl": "ce75371f5b56e3798d733a4f24b53b8058cdbe65",
        "clean_predictions_gemma_v1_realistic_random_s42.jsonl": "245163311d762383c4a2096cf172a87ea8b62d5e",
        "clean_predictions_gemma_v1_realistic_random_s43.jsonl": "6d703d646409c1885add8886de08cea86261cbda",
        "clean_predictions_gemma_v1_realistic_random_s44.jsonl": "5a2b0d4bc0f6397a1d03d550e371d503cf8064e1",
        "p1_predictions_gemma_v1_realistic_s43.jsonl": "22cc20a65e630cb2dba82635da53b0f85b58feb5",
        "p1_predictions_gemma_v1_realistic_s44.jsonl": "357c7d9eb04ec2fc64eb8dc3218417a497b3ff03",
        "p1_predictions_gemma_v1_realistic_random_s42.jsonl": "f590aa4b78a8a7ade611799ad271a50a454dfe01",
        "p1_predictions_gemma_v1_realistic_random_s43.jsonl": "ee3fe07b2c7da698ad0e71cc5d21f6e34f7cac94",
        "p1_predictions_gemma_v1_realistic_random_s44.jsonl": "b95bd13dc70648b05849dfcc82b6a2b3bf26d2de",
    },
    "gold100": {
        "asr_transcripts_and_nbest.jsonl": "bf5b05ae4fc94c43136746bc84318b01f722e213",
        # Round-2 (@407a4045c7cb)
        "clean_predictions_gemma_v1_clean_s42.jsonl": "eef5458287e5ea899726c4f96e834306fac3caed",
        "clean_predictions_gemma_v1_clean_s43.jsonl": "3c185e53fd06a9f40817e3d904af537fe454110f",
        "clean_predictions_gemma_v1_clean_s44.jsonl": "6ed565ef4ea2233e7d2ccb4563417bdc4a393f9e",
        "clean_predictions_gemma_v1_learned_s42.jsonl": "4e32e659b1518bc6da5b4f37d2eff8f9b5de1dd8",
        "clean_predictions_gemma_v1_learned_s43.jsonl": "60bda831ac269ff1642231dc7647cb2d499e71c4",
        "clean_predictions_gemma_v1_learned_s44.jsonl": "a611720d00c4acdcefc9999c81325f34092be222",
        "clean_predictions_gemma_v1_realistic_s42.jsonl": "15402a06864e5262eb0471c39a4d945e23f1cd10",
        "clean_predictions_qwen3_v1_clean_s42.jsonl": "8ebd1fdba18c099bacb5be1ae77122824d6daf90",
        "clean_predictions_qwen3_v1_clean_s43.jsonl": "b659815574c4256aa605b57fe39c27f2ae7fb61d",
        "clean_predictions_qwen3_v1_clean_s44.jsonl": "01decba2bc4b1a81f828ad77a4b260b29e36d81c",
        "clean_predictions_qwen3_v1_learned_s42.jsonl": "4dec573a52fd7feb17e84aba571a8000e61196e4",
        "clean_predictions_qwen3_v1_learned_s43.jsonl": "83b1fec740d6c5f327451ff2cd1a26680bdcb090",
        "clean_predictions_qwen3_v1_learned_s44.jsonl": "a50c1f1d56e7361cf407c88a13945f365a5be255",
        "p1_predictions_gemma_v1_clean_s42.jsonl": "74f0cef42aef39fd924204cc1478267eb41091aa",
        "p1_predictions_gemma_v1_clean_s43.jsonl": "60a7227d5c749e48529839c18dbb731451510a63",
        "p1_predictions_gemma_v1_clean_s44.jsonl": "c27bf358b63b5ea3495a02a77c0b7e6dc952eb96",
        "p1_predictions_gemma_v1_learned_s42.jsonl": "6a592d3fda71671ec717feb6bb69fdede1d024ff",
        "p1_predictions_gemma_v1_learned_s43.jsonl": "63cd6c7889d11a503005bc8fdf0029a4564496a3",
        "p1_predictions_gemma_v1_learned_s44.jsonl": "c2c78c012d160f59b93f528e585c0838c1ecfb87",
        "p1_predictions_gemma_v1_realistic_s42.jsonl": "31fd3f217ef6530fb0c778d3b138fc2f735d778b",
        "p1_predictions_qwen3_v1_clean_s42.jsonl": "f2e5055c8ac663059b1cfa3006d02260a7b838de",
        "p1_predictions_qwen3_v1_clean_s43.jsonl": "55a4eecf86e7ad7de4b0b23f0c571cb820e117e9",
        "p1_predictions_qwen3_v1_clean_s44.jsonl": "3558415bfe67119dbd8e5c71aebea37764cd6ae2",
        "p1_predictions_qwen3_v1_learned_s42.jsonl": "19e3d0f9e45a247fd87687446ba61d5dcb7e4f65",
        "p1_predictions_qwen3_v1_learned_s43.jsonl": "d1a3fcc5b1a34ba890068d0186c115f950f3b395",
        "p1_predictions_qwen3_v1_learned_s44.jsonl": "e21207e7158fe406ac2c8e3b70ff2dd5ec646617",
        # Round-2b (@e0f4ea038142)
        "clean_predictions_gemma_v1_realistic_s43.jsonl": "6c71a0390dc2c3a716f437578ca5100fc15ca652",
        "clean_predictions_gemma_v1_realistic_s44.jsonl": "517911b01f3ed08ccdec333fe4ef30329c711004",
        "clean_predictions_gemma_v1_realistic_random_s42.jsonl": "e7819fea11a55c3cd77714721efed72fd6c8bbd1",
        "clean_predictions_gemma_v1_realistic_random_s43.jsonl": "0e2183aa28a885c92af6e81d919f3827e9da41c3",
        "clean_predictions_gemma_v1_realistic_random_s44.jsonl": "1cb4ab8671a5913770f10739b90348cb1cd9b9d3",
        "p1_predictions_gemma_v1_realistic_s43.jsonl": "1acce39766187c52030f0f992f93fce4ed393265",
        "p1_predictions_gemma_v1_realistic_s44.jsonl": "7af3667f331bb4d0572d300f37ca789623f6ac62",
        "p1_predictions_gemma_v1_realistic_random_s42.jsonl": "837015e9a8debe919da13276b68762bce09ce7b0",
        "p1_predictions_gemma_v1_realistic_random_s43.jsonl": "6b64a72662ba247829ba9cf330658cf693a092c3",
        "p1_predictions_gemma_v1_realistic_random_s44.jsonl": "ab5fb8a73be552a07e8118e292dc856df5756109",
    },
}

EXPECTED_R2C_ARMS: Set[Tuple[str, int]] = {
    ("gemma_v1_realistic_norelabel", 42),
    ("gemma_v1_realistic_norelabel", 43),
    ("gemma_v1_realistic_norelabel", 44),
    ("qwen3_v1_realistic", 42),
    ("qwen3_v1_realistic", 43),
    ("qwen3_v1_realistic", 44),
}

REQUIRED_R2_BASELINE_ARMS: Sequence[Tuple[str, str, int]] = (
    ("gemma_v1_clean_s42", "gemma_v1_clean", 42),
    ("gemma_v1_clean_s43", "gemma_v1_clean", 43),
    ("gemma_v1_clean_s44", "gemma_v1_clean", 44),
    ("gemma_v1_learned_s42", "gemma_v1_learned", 42),
    ("gemma_v1_learned_s43", "gemma_v1_learned", 43),
    ("gemma_v1_learned_s44", "gemma_v1_learned", 44),
    ("gemma_v1_realistic_s42", "gemma_v1_realistic", 42),
    ("qwen3_v1_clean_s42", "qwen3_v1_clean", 42),
    ("qwen3_v1_clean_s43", "qwen3_v1_clean", 43),
    ("qwen3_v1_clean_s44", "qwen3_v1_clean", 44),
    ("qwen3_v1_learned_s42", "qwen3_v1_learned", 42),
    ("qwen3_v1_learned_s43", "qwen3_v1_learned", 43),
    ("qwen3_v1_learned_s44", "qwen3_v1_learned", 44),
)

REQUIRED_R2B_BASELINE_ARMS: Sequence[Tuple[str, str, int]] = (
    ("gemma_v1_realistic_s43", "gemma_v1_realistic", 43),
    ("gemma_v1_realistic_s44", "gemma_v1_realistic", 44),
    ("gemma_v1_realistic_random_s42", "gemma_v1_realistic_random", 42),
    ("gemma_v1_realistic_random_s43", "gemma_v1_realistic_random", 43),
    ("gemma_v1_realistic_random_s44", "gemma_v1_realistic_random", 44),
)

_ALL_BASELINE_ARM_NAMES: Set[str] = {a[0] for a in REQUIRED_R2_BASELINE_ARMS} | {
    a[0] for a in REQUIRED_R2B_BASELINE_ARMS
}

R2C_POSTHOC_CONTRASTS: Sequence[Tuple[str, str, str]] = (
    ("gemma_v1_realistic_vs_gemma_v1_realistic_norelabel", "gemma_v1_realistic_norelabel", "gemma_v1_realistic"),
    ("gemma_v1_realistic_norelabel_vs_gemma_v1_learned", "gemma_v1_learned", "gemma_v1_realistic_norelabel"),
    ("gemma_v1_realistic_norelabel_vs_gemma_v1_clean", "gemma_v1_clean", "gemma_v1_realistic_norelabel"),
    ("qwen3_v1_realistic_vs_qwen3_v1_learned", "qwen3_v1_learned", "qwen3_v1_realistic"),
    ("qwen3_v1_realistic_vs_qwen3_v1_clean", "qwen3_v1_clean", "qwen3_v1_realistic"),
    ("qwen3_v1_realistic_vs_gemma_v1_realistic", "gemma_v1_realistic", "qwen3_v1_realistic"),
)


def verify_r2c_baseline_blob_sha1(path: Path, eval_split: str, filename: str) -> None:
    """Cryptographically verify a frozen Round-2 / Round-2b file matches its pinned HF git blob SHA-1."""
    pinned_map = PINNED_R2C_BASELINE_BLOB_SHA1.get(eval_split)
    if not pinned_map or filename not in pinned_map:
        raise ValueError(f"Missing pinned R2c git blob SHA-1 entry for {eval_split}/{filename}")
    got = _git_blob_sha1(path.read_bytes())
    exp = pinned_map[filename]
    if got != exp:
        raise ValueError(
            f"Fail-closed: frozen R2c baseline file {eval_split}/{filename} git blob SHA-1 mismatch: "
            f"got {got}, expected {exp}!"
        )


def _expected_base_for_group(group: str) -> Tuple[str, str]:
    if group == "gemma_v1_realistic_norelabel":
        return PINNED_GEMMA_BASE, PINNED_GEMMA_REV
    if group == "qwen3_v1_realistic":
        return PINNED_QWEN3_BASE, PINNED_QWEN3_REV
    raise ValueError(f"Unknown Round-2c arm group {group!r}")


def validate_r2c_manifest(
    arm_specs: Sequence[Dict[str, Any]],
    require_pinned_revisions: bool = True,
) -> List[Dict[str, Any]]:
    """Fail-closed validation of the exact 6-arm post-hoc Round-2c manifest."""
    if not isinstance(arm_specs, (list, tuple)) or not arm_specs:
        raise ValueError("Round-2c manifest must be a non-empty list.")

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
                f"Round-2c manifest canonical name violation: got name={name!r}, expected {expected_name!r}!"
            )
        if name in _ALL_BASELINE_ARM_NAMES:
            raise ValueError(f"Round-2c manifest arm name collides with frozen baseline arm: {name!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate arm name in Round-2c manifest: {name!r}")
        if (group, raw_seed) in seen_group_seeds:
            raise ValueError(f"Duplicate (group, seed) in Round-2c manifest: {(group, raw_seed)!r}")
        seen_names.add(name)
        seen_group_seeds.add((group, raw_seed))

        exp_base, exp_rev = _expected_base_for_group(group)
        base_model = str(spec.get("base_model") or "").strip()
        base_rev = str(spec.get("base_revision") or "").strip()
        adapter = str(spec.get("adapter") or "").strip()
        adapter_rev = str(spec.get("adapter_revision") or "").strip()

        if base_model != exp_base or base_rev != exp_rev:
            raise ValueError(
                f"Round-2c arm {name!r} must use {exp_base}@{exp_rev}, got {base_model}@{base_rev}."
            )
        if not adapter:
            raise ValueError(f"Round-2c arm {name!r} is missing mandatory LoRA 'adapter'.")
        if require_pinned_revisions and not _SHA40_RE.fullmatch(adapter_rev):
            raise ValueError(f"Round-2c arm {name!r} requires 40-char hex adapter_revision, got {adapter_rev!r}.")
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

    missing = sorted(EXPECTED_R2C_ARMS - seen_group_seeds)
    unexpected = sorted(seen_group_seeds - EXPECTED_R2C_ARMS)
    if missing or unexpected:
        raise ValueError(f"Round-2c manifest mismatch! missing={missing}, unexpected={unexpected}")
    return normalized


def verify_single_r2c_adapter_provenance(
    spec: Dict[str, Any],
    artifact_fetcher: Optional[Callable[[str, str, str], bytes]] = None,
    allow_local_adapter_paths: bool = False,
) -> Dict[str, Any]:
    """Fail-closed remote provenance check for ONE Round-2c adapter (reused by eval AND RESUME=1 skip)."""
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

    expected_by_group: Dict[str, Dict[str, Any]] = {
        "gemma_v1_realistic_norelabel": {
            "model_id": PINNED_GEMMA_BASE,
            "model_revision": PINNED_GEMMA_REV,
            "max_seq_len": 1024,
            "global_opt_steps": 846,
            "retained_train_count": 4500,
            "dataset_revision": f"{PINNED_P2_V1_REV}_arm_d_norelabel",
            "train_targets_sha256": PINNED_R1_TRAIN_TARGETS_SHA256,
            "val_targets_sha256": PINNED_R1_VAL_TARGETS_SHA256,
        },
        "qwen3_v1_realistic": {
            "model_id": PINNED_QWEN3_BASE,
            "model_revision": PINNED_QWEN3_REV,
            "max_seq_len": 1280,
            "global_opt_steps": 1527,
            "retained_train_count": 8144,
            "dataset_revision": f"{PINNED_P2_V1_REV}_arm_d",
            "train_targets_sha256": PINNED_ARM_D_TRAIN_TARGETS_SHA256,
            "val_targets_sha256": PINNED_R1_VAL_TARGETS_SHA256,
        },
    }

    name = str(spec["name"])
    group = str(spec["group"])
    seed = int(spec["seed"])
    if group not in expected_by_group:
        raise ValueError(f"Unknown Round-2c arm group {group!r} for {name!r}")

    exp = expected_by_group[group]
    exp_tr_file_sha, exp_val_file_sha = PINNED_R2C_DATASET_FILE_SHA256[group]
    raw_met = artifact_fetcher(str(spec["adapter"]), str(spec["adapter_revision"]), "artifacts/sft_metrics.json")
    raw_ds = artifact_fetcher(str(spec["adapter"]), str(spec["adapter_revision"]), "artifacts/dataset_provenance.json")
    m = json.loads(raw_met.decode("utf-8"))
    dp = json.loads(raw_ds.decode("utf-8"))

    checks = [
        ("model_id", m.get("model_id"), exp["model_id"]),
        ("model_revision", m.get("model_revision"), exp["model_revision"]),
        ("seed", int(m.get("seed", -1)), seed),
        ("input_field", m.get("input_field"), "noisy_asr"),
        ("max_seq_len", int(m.get("max_seq_len", -1)), exp["max_seq_len"]),
        ("global_opt_steps", int(m.get("global_opt_steps", -1)), exp["global_opt_steps"]),
        ("selected_checkpoint_opt_step", int(m.get("selected_checkpoint_opt_step", -1)), exp["global_opt_steps"]),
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
        ("retained_train_count", int(m.get("retained_train_count", -1)), exp["retained_train_count"]),
        ("dataset_revision", m.get("dataset_revision"), exp["dataset_revision"]),
        ("train_targets_sha256", m.get("train_targets_sha256"), exp["train_targets_sha256"]),
        ("val_targets_sha256", m.get("val_targets_sha256"), exp["val_targets_sha256"]),
        ("train_jsonl_sha256", dp.get("train_jsonl_sha256"), exp_tr_file_sha),
        ("val_jsonl_sha256", dp.get("val_jsonl_sha256"), exp_val_file_sha),
    ]
    errs = [f"{k}={got!r} != {exp_v!r}" for k, got, exp_v in checks if got != exp_v]
    if abs(float(m.get("lr", -1.0)) - 2e-4) > 1e-12:
        errs.append(f"lr={m.get('lr')!r} != 0.0002")
    if errs:
        raise ValueError(f"Round-2c provenance failure for {name}: " + "; ".join(errs))

    return {
        "group": group,
        "seed": seed,
        "model_id": exp["model_id"],
        "model_revision": exp["model_revision"],
        "max_seq_len": exp["max_seq_len"],
        "global_opt_steps": exp["global_opt_steps"],
        "retained_train_count": exp["retained_train_count"],
        "dataset_revision": exp["dataset_revision"],
        "train_targets_sha256": exp["train_targets_sha256"],
        "val_targets_sha256": exp["val_targets_sha256"],
        "train_jsonl_sha256": exp_tr_file_sha,
        "val_jsonl_sha256": exp_val_file_sha,
        "metrics_sha256": hashlib.sha256(raw_met).hexdigest(),
    }


def verify_r2c_adapter_provenance(
    arm_specs: Sequence[Dict[str, Any]],
    artifact_fetcher: Optional[Callable[[str, str, str], bytes]] = None,
    allow_local_adapter_paths: bool = False,
) -> Dict[str, Dict[str, Any]]:
    verified: Dict[str, Dict[str, Any]] = {}
    for spec in arm_specs:
        verified[str(spec["name"])] = verify_single_r2c_adapter_provenance(
            spec,
            artifact_fetcher=artifact_fetcher,
            allow_local_adapter_paths=allow_local_adapter_paths,
        )
    return verified


def run_dev60_dual_parity_probe(
    asr_jsonl_path: Path,
    baseline_r2_dir: Path,
    device: str = "cuda",
    dtype_torch: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    seed: int = 42,
    verify_pinned_baseline_sha: bool = True,
    out_json_path: Optional[Path] = None,
    slm_factory: Callable[..., Tuple[Callable[..., List[str]], Callable[[], None]]] = _make_slm_generator,
) -> Dict[str, Any]:
    """
    Re-evaluate BOTH frozen `gemma_v1_realistic_s42` AND frozen `qwen3_v1_learned_s42` on Dev-60
    BEFORE training to confirm both model families match Session 3b/4a cleanly (>=95% per-item match,
    <=0.02 aggregate diff). Writes `out_json_path` atomically (fsync + os.replace) ONLY on pass.
    """
    seed_everything(seed)
    scorer_hashes = verify_frozen_scorer_hashes()
    summary_p = baseline_r2_dir / "round2_eval_summary.json"
    summary_bytes = summary_p.read_bytes()
    if verify_pinned_baseline_sha:
        got_sum_sha = hashlib.sha256(summary_bytes).hexdigest()
        if got_sum_sha != PINNED_R2_SUMMARY_SHA256["dev60"]:
            raise ValueError(
                f"Dev-60 parity probe summary SHA mismatch: got {got_sum_sha}, expected {PINNED_R2_SUMMARY_SHA256['dev60']}"
            )
        verify_r2c_baseline_blob_sha1(asr_jsonl_path, "dev60", "asr_transcripts_and_nbest.jsonl")
    summary = json.loads(summary_bytes.decode("utf-8"))
    items = load_jsonl(asr_jsonl_path)
    fp = _compute_eval_input_fingerprint(items, scorer_hashes)
    if fp != summary.get("eval_input_fingerprint"):
        raise ValueError("Dev-60 parity probe: eval_input_fingerprint mismatch!")

    probe_arms = ("gemma_v1_realistic_s42", "qwen3_v1_learned_s42")
    arm_reports: Dict[str, Any] = {}
    n_it = max(1, len(items))

    for arm_name in probe_arms:
        ref_p1_fn = f"p1_predictions_{arm_name}.jsonl"
        ref_cl_fn = f"clean_predictions_{arm_name}.jsonl"
        ref_p1_p = baseline_r2_dir / ref_p1_fn
        ref_cl_p = baseline_r2_dir / ref_cl_fn
        if verify_pinned_baseline_sha:
            verify_r2c_baseline_blob_sha1(ref_p1_p, "dev60", ref_p1_fn)
            verify_r2c_baseline_blob_sha1(ref_cl_p, "dev60", ref_cl_fn)
        ref_p1_tr = load_jsonl(ref_p1_p)
        ref_cl_tr = load_jsonl(ref_cl_p)
        ref_arm = summary["arms"][arm_name]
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
        expected_ids = [str(it["id"]) for it in items]
        for lbl_v, ref_tr, obs_tr in (("p1", ref_p1_tr, tr_p1), ("clean", ref_cl_tr, tr_cl)):
            if len(ref_tr) != len(items) or len(obs_tr) != len(items):
                raise RuntimeError(
                    f"Fail-closed Dev-60 dual parity probe length mismatch ({arm_name}/{lbl_v}): "
                    f"ref={len(ref_tr)}, obs={len(obs_tr)}, items={len(items)}"
                )
            if [str(r.get("id")) for r in ref_tr] != expected_ids or [str(r.get("id")) for r in obs_tr] != expected_ids:
                raise RuntimeError(f"Fail-closed Dev-60 dual parity probe ID misalignment ({arm_name}/{lbl_v})!")
            for r_ref, r_obs in zip(ref_tr, obs_tr):
                bd_r = r_ref.get("breakdown_core")
                bd_o = r_obs.get("breakdown_core")
                if not isinstance(bd_r, dict) or "task_success" not in bd_r or not isinstance(bd_o, dict) or "task_success" not in bd_o:
                    raise RuntimeError(f"Fail-closed Dev-60 dual parity probe missing breakdown_core.task_success ({arm_name}/{lbl_v})!")

        p1_dis = sum(
            1
            for r_ref, r_obs in zip(ref_p1_tr, tr_p1)
            if bool(r_ref["breakdown_core"]["task_success"]) != bool(r_obs["breakdown_core"]["task_success"])
        )
        cl_dis = sum(
            1
            for r_ref, r_obs in zip(ref_cl_tr, tr_cl)
            if bool(r_ref["breakdown_core"]["task_success"]) != bool(r_obs["breakdown_core"]["task_success"])
        )
        p1_match = 1.0 - (p1_dis / float(n_it))
        cl_match = 1.0 - (cl_dis / float(n_it))
        if abs(obs_p1 - exp_p1) > 0.02 or abs(obs_cl - exp_cl) > 0.02 or p1_match < 0.95 or cl_match < 0.95:
            raise RuntimeError(
                f"Fail-closed Dev-60 dual parity probe FAILED for {arm_name}: "
                f"obs_p1={obs_p1:.4f} (exp {exp_p1:.4f}, match={p1_match:.4f}, dis={p1_dis}/{n_it}), "
                f"obs_cl={obs_cl:.4f} (exp {exp_cl:.4f}, match={cl_match:.4f}, dis={cl_dis}/{n_it})"
            )
        arm_reports[arm_name] = {
            "expected_p1_task": exp_p1,
            "observed_p1_task": obs_p1,
            "expected_clean_task": exp_cl,
            "observed_clean_task": obs_cl,
            "p1_item_match_rate": round(p1_match, 4),
            "clean_item_match_rate": round(cl_match, 4),
            "p1_item_disagreements": p1_dis,
            "clean_item_disagreements": cl_dis,
        }

    res = {
        "n_items": len(items),
        "arms": arm_reports,
        "parity_passed": True,
        "runtime_versions": _runtime_versions(),
    }
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_json_path.with_suffix(out_json_path.suffix + ".tmp")
        with tmp_p.open("w", encoding="utf-8") as f:
            f.write(json.dumps(res, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, out_json_path)
    return res


def _select_pooled_dev_threshold(per_seed_curves: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Select one pooled Arm D Dev-60 threshold at >=80% mean valid coverage minimizing mean wrong-action rate."""
    by_theta: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for _sd, curve in per_seed_curves.items():
        for pt in curve:
            by_theta[float(pt["threshold"])].append(pt)

    pooled_curve: List[Dict[str, Any]] = []
    for th in sorted(by_theta.keys()):
        pts = by_theta[th]
        n_s = float(len(pts))
        pooled_curve.append(
            {
                "threshold": th,
                "mean_valid_coverage": round(sum(float(p["valid_response_coverage"]) for p in pts) / n_s, 4),
                "mean_wrong_action_rate": round(sum(float(p["wrong_action_rate_all"]) for p in pts) / n_s, 4),
                "mean_actionable_correct_rate": round(
                    sum(float(p.get("actionable_correct_action_rate") or 0.0) for p in pts) / n_s, 4
                ),
            }
        )
    eligible = [p for p in pooled_curve if p["mean_valid_coverage"] >= 0.80]
    if eligible:
        chosen = min(
            eligible,
            key=lambda p: (p["mean_wrong_action_rate"], -p["mean_actionable_correct_rate"], p["threshold"]),
        )
    else:
        chosen = max(pooled_curve, key=lambda p: p["mean_valid_coverage"])
    return {"selected": chosen, "coverage_gate_met": bool(eligible), "pooled_curve": pooled_curve}


def _memoize_batch_generator(gen_fn: Callable[..., List[str]]) -> Callable[..., List[str]]:
    """Cache deterministic greedy generations by (messages, max_new_tokens) so multi-threshold E5 runs the SLM ONCE."""
    cache: Dict[str, str] = {}

    def _wrapped(batch_msgs: Sequence[Any], max_new_tokens: int = 256) -> List[str]:
        keys = [json.dumps({"m": m, "t": int(max_new_tokens)}, ensure_ascii=False, sort_keys=True) for m in batch_msgs]
        miss_idxs = [i for i, k in enumerate(keys) if k not in cache]
        if miss_idxs:
            miss_msgs = [batch_msgs[i] for i in miss_idxs]
            miss_outs = gen_fn(miss_msgs, max_new_tokens=max_new_tokens)
            if len(miss_outs) != len(miss_msgs):
                raise RuntimeError(f"Memoized generator length mismatch: {len(miss_outs)} != {len(miss_msgs)}")
            for i, out_s in zip(miss_idxs, miss_outs):
                cache[keys[i]] = out_s
        return [cache[k] for k in keys]

    return _wrapped


def _evaluate_e5_on_arm_d(
    items: Sequence[Dict[str, Any]],
    arm_d_p1_traces_by_seed: Dict[int, List[Dict[str, Any]]],
    arm_summaries: Dict[str, Any],
    out_dir: Path,
    eval_split: str,
    scorer_hashes: Dict[str, str],
    eval_input_fingerprint: str,
    device: str = "cuda",
    dtype_torch: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    seed: int = 42,
    verify_pinned_baseline_sha: bool = True,
    dev_abstention_receipt_path: Optional[Path] = None,
    arm_d_specs: Sequence[Dict[str, Any]] = PINNED_ARM_D_ADAPTERS,
    slm_factory: Callable[..., Tuple[Callable[..., List[str]], Callable[[], None]]] = _make_slm_generator,
) -> Dict[str, Any]:
    """
    Evaluate E5 Whisper 5-best selective abstention across all 3 pinned Arm D Gemma seeds
    using the ALREADY-FROZEN `p1_nbest` hypotheses in `items` (zero Whisper re-decoding).
    """
    nbest_hyps: List[List[Dict[str, Any]]] = []
    for it in items:
        hyps = it.get("p1_nbest")
        if not isinstance(hyps, list) or len(hyps) != 5:
            raise ValueError(f"Missing frozen 5-best p1_nbest on item {it.get('id')!r}")
        nbest_hyps.append(hyps)
    _validate_nbest_not_collapsed(nbest_hyps, num_beams=5, min_clips=min(10, len(nbest_hyps)))

    # Assert E5 Arm D adapter pins match the frozen baseline summaries that supplied the greedy 1-best traces!
    expected_arm_names = [str(s["name"]) for s in arm_d_specs]
    expected_adapter_bindings = [
        {"name": str(s["name"]), "adapter": str(s["adapter"]), "adapter_revision": str(s["adapter_revision"])}
        for s in arm_d_specs
    ]
    for s in arm_d_specs:
        an = str(s["name"])
        base_entry = arm_summaries.get(an) or {}
        if base_entry.get("adapter") and (
            base_entry.get("adapter") != s["adapter"] or base_entry.get("adapter_revision") != s["adapter_revision"]
        ):
            raise ValueError(
                f"E5 Arm D adapter pin mismatch vs frozen summary for {an}: "
                f"spec={(s['adapter'], s['adapter_revision'])} != summary={(base_entry.get('adapter'), base_entry.get('adapter_revision'))}"
            )

    frozen_thetas: List[Tuple[str, float]] = []
    receipt_info: Optional[Dict[str, Any]] = None
    if eval_split == "gold100":
        if dev_abstention_receipt_path is None or not dev_abstention_receipt_path.exists():
            raise ValueError(
                "Fail-closed: Gold-100 E5 Arm D requires --dev-abstention-receipt-json from Dev-60!"
            )
        rec_obj = json.loads(dev_abstention_receipt_path.read_text(encoding="utf-8"))
        if rec_obj.get("schema_version") != "r2c_dev_abstention_receipt_v1":
            raise ValueError(f"Invalid R2c dev abstention receipt schema: {rec_obj.get('schema_version')!r}")
        if rec_obj.get("eval_split") != "dev60":
            raise ValueError(f"R2c dev abstention receipt eval_split={rec_obj.get('eval_split')!r} != 'dev60'")
        if rec_obj.get("arms") != expected_arm_names:
            raise ValueError(f"R2c dev abstention receipt arms mismatch: {rec_obj.get('arms')!r} != {expected_arm_names!r}")
        if rec_obj.get("arm_d_adapters") != expected_adapter_bindings:
            raise ValueError("R2c dev abstention receipt arm_d_adapters binding mismatch!")
        if rec_obj.get("scorer_hashes") != scorer_hashes:
            raise ValueError("R2c dev abstention receipt scorer_hashes mismatch!")
        rec_fp = str(rec_obj.get("eval_input_fingerprint") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", rec_fp):
            raise ValueError(f"R2c dev abstention receipt has invalid eval_input_fingerprint: {rec_fp!r}")
        if verify_pinned_baseline_sha and rec_fp != PINNED_R2_DEV60_FINGERPRINT:
            raise ValueError(
                f"R2c dev abstention receipt Dev-60 fingerprint mismatch: got {rec_fp}, expected {PINNED_R2_DEV60_FINGERPRINT}!"
            )
        # Re-verify pooled selection directly from stored pooled_curve so a manually edited threshold fails closed!
        stored_curve = rec_obj.get("pooled_curve")
        if not isinstance(stored_curve, list) or not stored_curve:
            raise ValueError("R2c dev abstention receipt missing non-empty pooled_curve!")
        elig_chk = [p for p in stored_curve if float(p["mean_valid_coverage"]) >= 0.80]
        if elig_chk:
            recomp = min(
                elig_chk,
                key=lambda p: (float(p["mean_wrong_action_rate"]), -float(p["mean_actionable_correct_rate"]), float(p["threshold"])),
            )
        else:
            recomp = max(stored_curve, key=lambda p: float(p["mean_valid_coverage"]))
        arm_d_theta = float(rec_obj["pooled_selected_threshold"])
        if arm_d_theta not in DEFAULT_ABSTENTION_THRESHOLDS or abs(arm_d_theta - float(recomp["threshold"])) > 1e-6:
            raise ValueError(
                f"Fail-closed: R2c receipt pooled_selected_threshold={arm_d_theta} does not match pooled_curve selection ({recomp['threshold']})!"
            )
        receipt_info = rec_obj
        frozen_thetas.append(("r2_frozen_0.75", PINNED_R2_FROZEN_THETA))
        if abs(arm_d_theta - PINNED_R2_FROZEN_THETA) > 1e-6:
            frozen_thetas.append(("dev60_arm_d_selected", arm_d_theta))

    per_seed_out: Dict[str, Any] = {}
    per_seed_curves: Dict[int, List[Dict[str, Any]]] = {}

    for spec in arm_d_specs:
        aname = str(spec["name"])
        sd = int(spec["seed"])
        greedy_tr = arm_d_p1_traces_by_seed[sd]
        print(f"[R2c-E5] Running frozen 5-best abstention on {aname} ({eval_split}, n={len(items)})...")
        gen_fn, cleanup_fn = slm_factory(
            base_model_dir=spec["base_model"],
            adapter_dir=spec["adapter"],
            device=device,
            dtype_torch=dtype_torch,
            base_revision=spec["base_revision"],
            adapter_revision=spec["adapter_revision"],
        )
        memo_gen = _memoize_batch_generator(gen_fn)
        try:
            if eval_split == "dev60":
                summ, tr = evaluate_nbest_slm_and_abstention(
                    records=items,
                    nbest_hyps=nbest_hyps,
                    generate_fn=memo_gen,
                    batch_size=batch_size,
                    weighting="uniform",
                    thresholds=DEFAULT_ABSTENTION_THRESHOLDS,
                    frozen_threshold=None,
                    expected_k=5,
                    greedy_1best_traces=greedy_tr,
                    seed=seed,
                )
                (out_dir / f"nbest_traces_{aname}_uniform.jsonl").write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in tr) + "\n", encoding="utf-8"
                )
                per_seed_out[aname] = summ
                per_seed_curves[sd] = summ["risk_coverage_curve"]
            else:
                # Gold-100: memo_gen ensures the SLM executes ONCE per seed even when 2 distinct frozen thetas are scored,
                # and saves traces for EVERY evaluated frozen threshold (zero Gold risk-coverage sweep!).
                pts_by_label: Dict[str, Any] = {}
                base_summ: Optional[Dict[str, Any]] = None
                for lbl, th in frozen_thetas:
                    summ_th, tr_th = evaluate_nbest_slm_and_abstention(
                        records=items,
                        nbest_hyps=nbest_hyps,
                        generate_fn=memo_gen,
                        batch_size=batch_size,
                        weighting="uniform",
                        frozen_threshold=th,
                        expected_k=5,
                        greedy_1best_traces=greedy_tr,
                        seed=seed,
                    )
                    assert summ_th["risk_coverage_curve"] is None
                    if base_summ is None:
                        base_summ = summ_th
                        (out_dir / f"nbest_traces_{aname}_uniform.jsonl").write_text(
                            "\n".join(json.dumps(r, ensure_ascii=False) for r in tr_th) + "\n", encoding="utf-8"
                        )
                    else:
                        (out_dir / f"nbest_traces_{aname}_{lbl}_uniform.jsonl").write_text(
                            "\n".join(json.dumps(r, ensure_ascii=False) for r in tr_th) + "\n", encoding="utf-8"
                        )
                    pts_by_label[lbl] = summ_th["selected_operating_point"]
                assert base_summ is not None
                per_seed_out[aname] = {
                    **base_summ,
                    "frozen_operating_points": pts_by_label,
                }
        finally:
            cleanup_fn()

    # Aggregate 3-seed summary across Arm D seeds
    def _mean_sd(vals: Sequence[float]) -> Tuple[float, float]:
        m = sum(vals) / float(len(vals))
        sd_v = (sum((x - m) ** 2 for x in vals) / float(max(1, len(vals) - 1))) ** 0.5 if len(vals) > 1 else 0.0
        return round(m, 4), round(sd_v, 4)

    seed_names = [str(s["name"]) for s in arm_d_specs]
    oracle_task_m, oracle_task_sd = _mean_sd([float(per_seed_out[n]["oracle_kbest_task_success_core"]) for n in seed_names])
    oracle_ent_m, oracle_ent_sd = _mean_sd([float(per_seed_out[n]["oracle_kbest_key_entity_acc"]) for n in seed_names])
    beam1_task_m, _ = _mean_sd([float(per_seed_out[n]["beam_top1_task_success_core"]) for n in seed_names])
    greedy1_wrong_m, _ = _mean_sd([float(per_seed_out[n]["greedy_1best_wrong_action_rate_all"]) for n in seed_names])

    e5_summary: Dict[str, Any] = {
        "eval_split": eval_split,
        "arms": seed_names,
        "oracle_kbest_task_mean": oracle_task_m,
        "oracle_kbest_task_sd": oracle_task_sd,
        "oracle_kbest_entity_mean": oracle_ent_m,
        "oracle_kbest_entity_sd": oracle_ent_sd,
        "beam_top1_task_mean": beam1_task_m,
        "greedy_1best_wrong_action_mean": greedy1_wrong_m,
        "per_seed": per_seed_out,
    }

    if eval_split == "dev60":
        pooled = _select_pooled_dev_threshold(per_seed_curves)
        e5_summary["pooled_dev60_selection"] = pooled
        receipt = {
            "schema_version": "r2c_dev_abstention_receipt_v1",
            "eval_split": "dev60",
            "arms": seed_names,
            "arm_d_adapters": expected_adapter_bindings,
            "coverage_gate_met": bool(pooled["coverage_gate_met"]),
            "pooled_selected_threshold": float(pooled["selected"]["threshold"]),
            "pooled_selected_metrics": pooled["selected"],
            "pooled_curve": pooled["pooled_curve"],
            "per_seed_selected_thresholds": {
                n: float(per_seed_out[n]["selected_operating_point"]["threshold"]) for n in seed_names
            },
            "eval_input_fingerprint": eval_input_fingerprint,
            "scorer_hashes": scorer_hashes,
        }
        rec_p = out_dir / "r2c_dev_abstention_receipt.json"
        rec_p.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        e5_summary["dev_abstention_receipt_path"] = str(rec_p)
    else:
        agg_by_lbl: Dict[str, Any] = {}
        for lbl, th in frozen_thetas:
            pts = [per_seed_out[n]["frozen_operating_points"][lbl] for n in seed_names]
            cov_m, cov_sd = _mean_sd([float(p["valid_response_coverage"]) for p in pts])
            wa_m, wa_sd = _mean_sd([float(p["wrong_action_rate_all"]) for p in pts])
            red_m, red_sd = _mean_sd([float(p["wrong_action_rel_reduction_vs_greedy_1best"]) for p in pts])
            sel_vals = [float(p["selective_task_success"]) for p in pts if p.get("selective_task_success") is not None]
            sel_m, sel_sd = _mean_sd(sel_vals) if sel_vals else (0.0, 0.0)
            prec_vals = [
                float(p["abstain_precision_on_wrong_actions"])
                for p in pts
                if p.get("abstain_precision_on_wrong_actions") is not None
            ]
            prec_m, _ = _mean_sd(prec_vals) if prec_vals else (0.0, 0.0)
            agg_by_lbl[lbl] = {
                "threshold": th,
                "valid_coverage_mean": cov_m,
                "valid_coverage_sd": cov_sd,
                "wrong_action_rate_mean": wa_m,
                "wrong_action_rate_sd": wa_sd,
                "wrong_action_rel_reduction_vs_greedy_mean": red_m,
                "wrong_action_rel_reduction_vs_greedy_sd": red_sd,
                "selective_task_success_mean": sel_m,
                "selective_task_success_sd": sel_sd,
                "abstain_precision_mean": prec_m,
            }
        e5_summary["frozen_operating_points_3seed_mean"] = agg_by_lbl
        e5_summary["dev_abstention_receipt"] = receipt_info
        e5_summary["risk_coverage_curve"] = None

    return e5_summary


def run_r2c_posthoc_eval(
    arm_specs: Sequence[Dict[str, Any]],
    asr_jsonl_path: Path,
    baseline_r2_dir: Path,
    baseline_r2b_dir: Path,
    out_dir: Path,
    eval_split: str = "gold100",
    device: str = "cuda",
    dtype_torch: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    seed: int = 42,
    resume: bool = False,
    run_e5_arm_d: bool = True,
    dev_abstention_receipt_path: Optional[Path] = None,
    arm_d_e5_specs: Sequence[Dict[str, Any]] = PINNED_ARM_D_ADAPTERS,
    require_pinned_revisions: bool = True,
    verify_provenance: bool = True,
    verify_pinned_baseline_sha: bool = True,
    artifact_fetcher: Optional[Callable[[str, str, str], bytes]] = None,
    slm_factory: Callable[..., Tuple[Callable[..., List[str]], Callable[[], None]]] = _make_slm_generator,
) -> Dict[str, Any]:
    """
    Evaluate the 6 new Round-2c adapters + 3-seed Arm D E5 abstention on frozen Dev-60 / Gold-100 ASR,
    merging with all 18 verified Round-2 & Round-2b baseline arms.
    """
    seed_everything(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    scorer_hashes = verify_frozen_scorer_hashes()
    validated_specs = validate_r2c_manifest(arm_specs, require_pinned_revisions=require_pinned_revisions)
    provenance_map = (
        verify_r2c_adapter_provenance(validated_specs, artifact_fetcher=artifact_fetcher)
        if verify_provenance
        else {}
    )

    # Verify Round-2 & Round-2b frozen summaries + ASR input file
    r2_sum_p = baseline_r2_dir / "round2_eval_summary.json"
    r2b_sum_p = baseline_r2b_dir / f"round2b_posthoc_{eval_split}_summary.json"
    if not r2_sum_p.exists() or not r2b_sum_p.exists():
        raise FileNotFoundError(f"Missing frozen summaries: {r2_sum_p}, {r2b_sum_p}")

    r2_bytes = r2_sum_p.read_bytes()
    r2b_bytes = r2b_sum_p.read_bytes()
    r2_sha = hashlib.sha256(r2_bytes).hexdigest()
    r2b_sha = hashlib.sha256(r2b_bytes).hexdigest()
    if verify_pinned_baseline_sha:
        if r2_sha != PINNED_R2_SUMMARY_SHA256[eval_split]:
            raise ValueError(f"Round-2 {eval_split} summary SHA mismatch: {r2_sha} != {PINNED_R2_SUMMARY_SHA256[eval_split]}")
        if r2b_sha != PINNED_R2B_SUMMARY_SHA256[eval_split]:
            raise ValueError(f"Round-2b {eval_split} summary SHA mismatch: {r2b_sha} != {PINNED_R2B_SUMMARY_SHA256[eval_split]}")
        verify_r2c_baseline_blob_sha1(asr_jsonl_path, eval_split, "asr_transcripts_and_nbest.jsonl")

    r2_summary = json.loads(r2_bytes.decode("utf-8"))
    r2b_summary = json.loads(r2b_bytes.decode("utf-8"))
    if r2_summary.get("eval_split") != eval_split or r2b_summary.get("eval_split") != eval_split:
        raise ValueError("Baseline summary eval_split mismatch!")
    if r2_summary.get("scorer_hashes") != scorer_hashes or r2b_summary.get("scorer_hashes") != scorer_hashes:
        raise ValueError("Baseline summary scorer_hashes mismatch!")

    items = load_jsonl(asr_jsonl_path)
    if len(items) != int(r2_summary["n_items"]) or len(items) != int(r2b_summary["n_items"]):
        raise ValueError("ASR JSONL count mismatch vs frozen baseline summaries.")
    eval_input_fingerprint = _compute_eval_input_fingerprint(items, scorer_hashes)
    if (
        eval_input_fingerprint != r2_summary.get("eval_input_fingerprint")
        or eval_input_fingerprint != r2b_summary.get("eval_input_fingerprint")
    ):
        raise ValueError("Fail-closed: eval_input_fingerprint mismatch vs frozen baseline summaries!")
    expected_ids = [str(it["id"]) for it in items]

    # 1. Load & cryptographically verify all 18 frozen baseline arms (13 from R2 + 5 from R2b)
    traces_p1_by_group: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    traces_clean_by_group: Dict[str, Dict[int, List[Dict[str, Any]]]] = defaultdict(dict)
    arm_summaries: Dict[str, Any] = {}

    def _load_baseline_batch(
        arms_list: Sequence[Tuple[str, str, int]],
        base_dir: Path,
        arms_dict: Dict[str, Any],
        src_tag: str,
    ) -> None:
        for arm_name, arm_group, arm_seed in arms_list:
            if arm_name not in arms_dict:
                raise ValueError(f"{src_tag} summary missing required arm {arm_name!r}.")
            p1_fn = f"p1_predictions_{arm_name}.jsonl"
            cl_fn = f"clean_predictions_{arm_name}.jsonl"
            p1_p = base_dir / p1_fn
            cl_p = base_dir / cl_fn
            if not p1_p.exists() or not cl_p.exists():
                raise FileNotFoundError(f"Missing baseline traces for {arm_name} in {base_dir}")
            if verify_pinned_baseline_sha:
                verify_r2c_baseline_blob_sha1(p1_p, eval_split, p1_fn)
                verify_r2c_baseline_blob_sha1(cl_p, eval_split, cl_fn)
            tr_p1 = load_jsonl(p1_p)
            tr_cl = load_jsonl(cl_p)
            if [str(r.get("id")) for r in tr_p1] != expected_ids or [str(r.get("id")) for r in tr_cl] != expected_ids:
                raise ValueError(f"Baseline trace IDs misaligned for {arm_name}!")
            _verify_trace_matches_summary(tr_p1, arms_dict[arm_name]["p1_asr"]["overall"], f"p1:{arm_name}")
            _verify_trace_matches_summary(tr_cl, arms_dict[arm_name]["clean"]["overall"], f"clean:{arm_name}")
            traces_p1_by_group[arm_group][arm_seed] = tr_p1
            traces_clean_by_group[arm_group][arm_seed] = tr_cl
            arm_summaries[arm_name] = {**arms_dict[arm_name], "source": src_tag}

    _load_baseline_batch(REQUIRED_R2_BASELINE_ARMS, baseline_r2_dir, r2_summary["arms"], "frozen_round2")
    _load_baseline_batch(REQUIRED_R2B_BASELINE_ARMS, baseline_r2b_dir, r2b_summary["new_arms"], "frozen_round2b")

    # 2. Evaluate all 6 new Round-2c adapters
    new_arm_summaries: Dict[str, Any] = {}
    for spec in validated_specs:
        arm_name = spec["name"]
        arm_group = spec["group"]
        arm_seed = spec["seed"]
        resumed = _try_load_resumed_arm(out_dir, spec, expected_ids, eval_input_fingerprint) if resume else None
        if resumed is not None:
            sum_clean, tr_clean, sum_p1, tr_p1 = resumed
            print(f"[R2c-PostHoc] Resumed verified cached arm={arm_name}")
        else:
            print(f"[R2c-PostHoc] Evaluating arm={arm_name} (group={arm_group}, seed={arm_seed})...")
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

        entry = {**spec, "clean": sum_clean, "p1_asr": sum_p1, "source": "round2c_posthoc"}
        new_arm_summaries[arm_name] = entry
        arm_summaries[arm_name] = entry
        traces_p1_by_group[arm_group][arm_seed] = tr_p1
        traces_clean_by_group[arm_group][arm_seed] = tr_clean

    # 3. 3-seed post-hoc comparisons + separated 6-test Holm-Bonferroni
    comparisons: Dict[str, Any] = {}
    raw_pvals: Dict[str, float] = {}
    for comp_key, grp_a, grp_b in R2C_POSTHOC_CONTRASTS:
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

    group_overview: Dict[str, Any] = {}
    for grp in (
        "gemma_v1_clean",
        "gemma_v1_learned",
        "gemma_v1_realistic_norelabel",
        "gemma_v1_realistic",
        "gemma_v1_realistic_random",
        "qwen3_v1_clean",
        "qwen3_v1_learned",
        "qwen3_v1_realistic",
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

    # 4. E5 Whisper 5-best selective abstention on 3-seed Arm D
    e5_arm_d: Optional[Dict[str, Any]] = None
    if run_e5_arm_d:
        e5_arm_d = _evaluate_e5_on_arm_d(
            items=items,
            arm_d_p1_traces_by_seed=traces_p1_by_group["gemma_v1_realistic"],
            arm_summaries=arm_summaries,
            out_dir=out_dir,
            eval_split=eval_split,
            scorer_hashes=scorer_hashes,
            eval_input_fingerprint=eval_input_fingerprint,
            device=device,
            dtype_torch=dtype_torch,
            batch_size=batch_size,
            seed=seed,
            verify_pinned_baseline_sha=verify_pinned_baseline_sha,
            dev_abstention_receipt_path=dev_abstention_receipt_path,
            arm_d_specs=arm_d_e5_specs,
            slm_factory=slm_factory,
        )

    summary = {
        "schema_version": "r2c_posthoc_mechanism_closer_v1",
        "study_phase": "round2c_posthoc_mechanism_and_cross_family_closer",
        "posthoc_exploratory_only": True,
        "preregistered_round2_dev_oid": PREREGISTERED_R2_DEV_OID,
        "preregistered_round2_gold_4a_oid": PREREGISTERED_R2_GOLD_4A_OID,
        "preregistered_round2_combined_4b_oid": PREREGISTERED_R2_GOLD_COMBINED_4B_OID,
        "posthoc_round2b_oid": POSTHOC_R2B_OID,
        "baseline_r2_summary_sha256": r2_sha,
        "baseline_r2b_summary_sha256": r2b_sha,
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
        "posthoc_holm_bonferroni": {
            "raw_pvalues": raw_pvals,
            "adjusted_pvalues": holm_adj,
        },
        "e5_nbest_arm_d": e5_arm_d,
    }
    (out_dir / f"round2c_posthoc_{eval_split}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Round-2c Post-Hoc Mechanism & Cross-Family Closer.")
    parser.add_argument("--eval-split", choices=["dev60", "gold100"], required=True)
    parser.add_argument("--arm-manifest-json", type=Path, default=None)
    parser.add_argument("--asr-jsonl", type=Path, required=True)
    parser.add_argument("--baseline-r2-dir", type=Path, required=True)
    parser.add_argument("--baseline-r2b-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dev-abstention-receipt-json", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-e5-arm-d", action="store_true")
    parser.add_argument("--dev60-parity-probe-only", action="store_true")
    parser.add_argument("--dev60-parity-probe-out", type=Path, default=None)
    args = parser.parse_args(argv)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if args.dev60_parity_probe_only:
        res = run_dev60_dual_parity_probe(
            asr_jsonl_path=args.asr_jsonl,
            baseline_r2_dir=args.baseline_r2_dir,
            device=args.device,
            dtype_torch=dtype_map[args.dtype],
            batch_size=args.batch_size,
            seed=args.seed,
            out_json_path=args.dev60_parity_probe_out,
        )
        print(json.dumps(res, indent=2))
        return

    if args.arm_manifest_json is None or args.output_dir is None or args.baseline_r2b_dir is None:
        raise SystemExit(
            "--arm-manifest-json, --baseline-r2b-dir, and --output-dir are required unless --dev60-parity-probe-only is set."
        )
    arm_specs = json.loads(args.arm_manifest_json.read_text(encoding="utf-8"))
    summary = run_r2c_posthoc_eval(
        arm_specs=arm_specs,
        asr_jsonl_path=args.asr_jsonl,
        baseline_r2_dir=args.baseline_r2_dir,
        baseline_r2b_dir=args.baseline_r2b_dir,
        out_dir=args.output_dir,
        eval_split=args.eval_split,
        device=args.device,
        dtype_torch=dtype_map[args.dtype],
        batch_size=args.batch_size,
        seed=args.seed,
        resume=args.resume,
        run_e5_arm_d=not args.skip_e5_arm_d,
        dev_abstention_receipt_path=args.dev_abstention_receipt_json,
    )
    print(
        f"[R2c-PostHoc] Complete ({args.eval_split}, n={summary['n_items']}) in {summary['elapsed_minutes']}m -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()
