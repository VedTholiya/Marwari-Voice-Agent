"""
Pack recorded Marwari audio clips (audio/gold_001.wav .. gold_100.wav or .m4a/.mp3/.flac) +
marwari_gold_100_prompts.jsonl into a 16 kHz Hugging Face Audio Dataset and push to Hub.

Usage:
  python3 marwari_gold_eval_kit/pack_gold_dataset.py --repo Ved-iitm/marwari-farmer-voice-eval-100 --dry-run
  python3 marwari_gold_eval_kit/pack_gold_dataset.py --repo Ved-iitm/marwari-farmer-voice-eval-100
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Optional

SUPPORTED_AUDIO_EXTS = (".wav", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".aac")


def resolve_audio_path(base_dir: Path, expected_rel_path: str) -> Optional[Path]:
    """Find the recorded clip, accepting common phone recording extensions if .wav is absent."""
    exact = base_dir / expected_rel_path
    if exact.exists():
        return exact
    stem_dir = exact.parent
    stem = exact.stem
    for ext in SUPPORTED_AUDIO_EXTS:
        cand = stem_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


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
        help="Scan local audio clips and print intent/extension coverage without pushing to HF Hub.",
    )
    args = parser.parse_args()

    jsonl_path = Path(args.jsonl).resolve()
    base = jsonl_path.parent

    rows = []
    missing = []
    ext_counts: Counter[str] = Counter()
    intent_counts: Counter[str] = Counter()

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            audio_path = resolve_audio_path(base, rec["audio_file"])
            if audio_path is None:
                missing.append(rec["id"])
                continue
            ext_counts[audio_path.suffix.lower()] += 1
            intent_counts[rec["intent"]] += 1
            rows.append(
                {
                    "id": rec["id"],
                    "audio": str(audio_path),
                    "speaker_id": rec.get("speaker_id", "spk_01"),
                    "intent": rec["intent"],
                    "difficulty": rec["difficulty"],
                    "transcript": rec["transcript_marwari"],
                    "english_gloss": rec["english_gloss"],
                    "expected_slots_json": json.dumps(rec["expected_slots"], ensure_ascii=False),
                    "domain_entities": rec["domain_entities"],
                }
            )

    print(f"Found {len(rows)} recorded clips ({len(missing)} not yet recorded).")
    if ext_counts:
        print("  File formats:", dict(ext_counts))
    if intent_counts:
        print("  By intent   :", dict(intent_counts))

    if args.dry_run:
        if missing:
            preview = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
            print(f"  Missing IDs ({len(missing)}): {preview}")
        print("[dry-run] Skipping Hugging Face upload.")
        return

    if not rows:
        raise SystemExit(
            f"No audio files found yet in {base / 'audio'}. "
            "Place WAV/M4A files as audio/gold_001.wav (or .m4a) etc."
        )

    non_wav = {ext for ext in ext_counts if ext not in {".wav", ".flac", ".ogg"}}
    if non_wav:
        print(
            f"Note: Found compressed audio formats {sorted(non_wav)}. "
            "Make sure `ffmpeg` is installed if Hugging Face `datasets` needs to decode them."
        )

    from datasets import Audio, Dataset

    ds = Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=16_000))
    ds.push_to_hub(args.repo, private=not args.public)
    visibility = "public" if args.public else "private"
    print(f"✓ Pushed {len(ds)} gold Marwari clips ({visibility}) to https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
