"""
Pack recorded Marwari audio clips (audio/gold_001.wav .. gold_100.wav or .m4a/.mp3/.flac) +
marwari_gold_100_prompts.jsonl into a 16 kHz Hugging Face Audio Dataset and push to Hub.

Usage:
  .venv/bin/python marwari_gold_eval_kit/pack_gold_dataset.py --dry-run
  .venv/bin/python marwari_gold_eval_kit/pack_gold_dataset.py --repo Ved-iitm/marwari-farmer-voice-eval-100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.gold_recorder import (  # noqa: E402
    SUPPORTED_AUDIO_EXTS,
    pack_and_push_gold_dataset,
    resolve_existing_audio,
)


def resolve_audio_path(base_dir: Path, expected_rel_path: str) -> Optional[Path]:
    """Find the recorded clip, accepting common phone recording extensions if .wav is absent."""
    return resolve_existing_audio(base_dir, expected_rel_path)


def main() -> None:
    default_jsonl = Path(__file__).resolve().parent / "marwari_gold_100_prompts.jsonl"

    parser = argparse.ArgumentParser(
        description="Pack recorded Marwari gold eval clips into a 16 kHz HF Audio Dataset."
    )
    parser.add_argument(
        "--jsonl",
        default=str(default_jsonl),
        help=f"Path to prompts JSONL (default: {default_jsonl})",
    )
    parser.add_argument(
        "--repo",
        default="Ved-iitm/marwari-farmer-voice-eval-100",
        help="HF dataset repo, e.g. Ved-iitm/marwari-farmer-voice-eval-100",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Push as a public dataset (default: private).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan local audio clips and print intent/speaker/format coverage without pushing to HF Hub.",
    )
    args = parser.parse_args()

    try:
        summary = pack_and_push_gold_dataset(
            jsonl_path=args.jsonl,
            repo=args.repo,
            public=args.public,
            dry_run=args.dry_run,
        )
    except (ValueError, RuntimeError) as err:
        raise SystemExit(str(err)) from err

    print(
        f"Found {summary['recorded_count']} recorded clips "
        f"({summary['missing_count']} not yet recorded, "
        f"{summary['total_duration_sec']:.1f}s total)."
    )
    if summary["by_format"]:
        print("  File formats:", summary["by_format"])
    if summary["by_speaker"]:
        print("  By speaker  :", summary["by_speaker"])
    if summary["by_intent"]:
        print("  By intent   :", summary["by_intent"])
    for warning in summary["warnings"]:
        print(f"  Warning     : {warning}")

    if args.dry_run:
        missing = summary["missing_ids"]
        if missing:
            preview = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
            print(f"  Missing IDs ({len(missing)}): {preview}")
        print("[dry-run] Skipping Hugging Face upload.")
        return

    print(
        f"Pushed {summary['recorded_count']} gold Marwari clips "
        f"({summary['visibility']}) to {summary['url']}"
    )


if __name__ == "__main__":
    main()
