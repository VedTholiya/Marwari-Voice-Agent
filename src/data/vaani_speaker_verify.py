"""
Stage 0 CPU Verifier for Full VAANI (`ARTPARK-IISc/Vaani`) `speakerID` Disjointness.

Goal:
  Resolve the Phase P1 validity caveat (`speaker_disjoint_verified=false`) at $0 GPU cost by
  checking whether `ARTPARK-IISc/Vaani` gated access is granted and joining its `speakerID`
  metadata onto the official `ARTPARK-IISc/Vaani-transcription-part` (`Marwari` + `Rajasthani`)
  `train`, `validation`, and `test` partitions.

Zero-black-box design:
  - Performs a lightweight HF repo access check first; if HTTP 401/403, records `status="gated_pending"`
    without failing the rest of Stage 0.
  - Supports pure-metadata verification over Parquet/JSON rows (`verify_speaker_join()`), checking:
      1. Exact clip resolution rate across `train`, `validation`, and `test`
      2. Pairwise `speakerID` overlap across (`train` vs `val`, `train` vs `test`, `val` vs `test`)
      3. Whether `speaker_disjoint_verified` can honestly flip from `False` to `True` (strictly
         requires 100% clip resolution AND zero cross-partition `speakerID` overlap).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

FULL_VAANI_REPO = "ARTPARK-IISc/Vaani"
TRANSCRIPTION_VAANI_REPO = "ARTPARK-IISc/Vaani-transcription-part"


def extract_clip_key(audio_path: Optional[str]) -> Optional[str]:
    """Normalize a VAANI audio path to its canonical basename (without directory prefix)."""
    if not audio_path:
        return None
    name = Path(str(audio_path)).name.strip()
    return name if name else None


_PLACEHOLDER_SPEAKER_IDS = frozenset({"", "none", "null", "nan", "na", "n/a", "unknown", "pending", "missing"})


def _is_valid_real_speaker_id(spk: Any) -> bool:
    if spk is None:
        return False
    s = str(spk).strip().lower()
    if s in _PLACEHOLDER_SPEAKER_IDS:
        return False
    if s.startswith(("unknown", "missing", "unassigned", "placeholder")):
        return False
    return True


def verify_speaker_join(
    partition_clips: Dict[str, Sequence[str]],
    metadata_speaker_by_clip: Dict[str, str],
) -> Dict[str, Any]:
    """
    Join full-VAANI `speakerID` metadata onto official `train`/`validation`/`test` clip basenames.

    `speaker_disjoint_verified` is True ONLY when:
      - Every partition is non-empty,
      - Zero basename collisions occur across partitions,
      - 100% of clips resolve to a non-placeholder genuine `speakerID`, AND
      - Pairwise `speakerID` overlap across ALL three partition pairs is strictly 0.
    """
    partitions = ("train", "validation", "test")
    resolved_speakers: Dict[str, Set[str]] = {p: set() for p in partitions}
    seen_basenames: Dict[str, Set[str]] = {p: set() for p in partitions}
    counts: Dict[str, Dict[str, int]] = {}

    for part in partitions:
        clips = [extract_clip_key(c) for c in partition_clips.get(part, ())]
        total = len(clips)
        resolved = 0
        unresolved = 0
        for ck in clips:
            if ck:
                seen_basenames[part].add(ck)
            raw_spk = metadata_speaker_by_clip.get(ck) if ck else None
            if _is_valid_real_speaker_id(raw_spk):
                resolved += 1
                resolved_speakers[part].add(str(raw_spk).strip())
            else:
                unresolved += 1
        counts[part] = {
            "total_clips": total,
            "resolved_clips": resolved,
            "unresolved_clips": unresolved,
            "unique_speakers": len(resolved_speakers[part]),
        }

    basename_collisions = {
        "train_val": len(seen_basenames["train"] & seen_basenames["validation"]),
        "train_test": len(seen_basenames["train"] & seen_basenames["test"]),
        "val_test": len(seen_basenames["validation"] & seen_basenames["test"]),
    }
    overlaps = {
        "train_val": len(resolved_speakers["train"] & resolved_speakers["validation"]),
        "train_test": len(resolved_speakers["train"] & resolved_speakers["test"]),
        "val_test": len(resolved_speakers["validation"] & resolved_speakers["test"]),
    }
    all_nonempty = all(counts[p]["total_clips"] > 0 for p in partitions)
    all_resolved = all(counts[p]["unresolved_clips"] == 0 for p in partitions)
    zero_overlap = all(v == 0 for v in overlaps.values())
    zero_basename_collisions = all(v == 0 for v in basename_collisions.values())
    verified = bool(all_nonempty and all_resolved and zero_overlap and zero_basename_collisions)

    return {
        "speaker_disjoint_verified": verified,
        "all_clips_resolved": all_resolved,
        "zero_cross_partition_speaker_overlap": zero_overlap,
        "zero_basename_collisions": zero_basename_collisions,
        "basename_collisions": basename_collisions,
        "partition_stats": counts,
        "speaker_overlaps": overlaps,
    }


def probe_full_vaani_access(
    full_repo: str = FULL_VAANI_REPO,
    languages: Sequence[str] = ("Marwari", "Rajasthani"),
) -> Dict[str, Any]:
    """
    Lightweight HF Hub access probe for `ARTPARK-IISc/Vaani` without downloading full audio shards.
    Checks repo metadata and lists only `audio/<language>/` subtrees via `list_repo_tree`.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        info = api.repo_info(repo_id=full_repo, repo_type="dataset")
    except Exception as exc:
        return {
            "repo": full_repo,
            "status": "gated_or_unavailable",
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
            "speaker_disjoint_verified": False,
        }

    parquet_paths: Dict[str, List[str]] = {}
    sample_access_error: Optional[str] = None
    for lang in languages:
        try:
            entries = list(
                api.list_repo_tree(
                    repo_id=full_repo,
                    path_in_repo=f"audio/{lang}",
                    repo_type="dataset",
                    recursive=False,
                )
            )
            parquet_paths[lang] = sorted(
                e.path for e in entries if getattr(e, "path", "").endswith(".parquet")
            )
        except Exception as exc:
            sample_access_error = f"{type(exc).__name__}: {str(exc)[:240]}"
            parquet_paths[lang] = []

    # Test authenticated HEAD on one parquet shard to distinguish public repo_info from gated data access
    shard_accessible = False
    tested_shard: Optional[str] = None
    for lang in languages:
        if parquet_paths.get(lang):
            tested_shard = parquet_paths[lang][0]
            break
    if tested_shard:
        try:
            from huggingface_hub import get_hf_file_metadata, hf_hub_url

            url = hf_hub_url(repo_id=full_repo, filename=tested_shard, repo_type="dataset")
            meta = get_hf_file_metadata(url)
            shard_accessible = bool(meta and getattr(meta, "size", 0) > 0)
        except Exception as exc:
            sample_access_error = f"{type(exc).__name__}: {str(exc)[:240]}"
            shard_accessible = False

    return {
        "repo": full_repo,
        "sha": getattr(info, "sha", None),
        "status": "accessible" if shard_accessible else "gated_pending",
        "tested_shard": tested_shard,
        "parquet_counts": {k: len(v) for k, v in parquet_paths.items()},
        "error": sample_access_error,
        "speaker_disjoint_verified": False,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Check full ARTPARK-IISc/Vaani access and verify speakerID disjointness.")
    parser.add_argument("--probe-only", action="store_true", help="Only probe HF gated access & shard listing.")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/round2_stage0/vaani_speaker_audit.json"))
    args = parser.parse_args(argv)

    result = probe_full_vaani_access()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
