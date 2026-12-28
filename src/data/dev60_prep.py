"""
Dev-60 Real-Speech Validation Kit Builder (Zero Gold-100 Contamination).

Samples a deterministic, intent- and difficulty-stratified 60-prompt subset strictly from
the pinned Phase P2 validation split (`val.jsonl`, 500 rows), verifies ZERO overlap with both
`train.jsonl` and Gold-100 (`GoldLeakageGuard`), and writes a GoldRecorder-compatible JSONL
under `dev60_eval_kit/marwari_dev_60_prompts.jsonl` so Ved can record real Marwari validation
speech using the existing browser recorder (`src/data/gold_recorder_app.py`) without ever
touching `marwari_gold_eval_kit/` or `Ved-iitm/marwari-farmer-voice-eval-100`.

Stratified 60-clip quotas (matching P2/Gold distribution):
  - mandi_price:      18
  - govt_scheme:      13
  - weather_forecast: 12
  - crop_advisory:     9
  - clarify:           4
  - out_of_scope:      4
  Total:              60
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.asr.eval_asr import normalize_devanagari
from src.data.synth_farmer import (
    DEFAULT_GOLD_JSONL,
    GoldLeakageGuard,
    _CROP_HI,
    _ISSUE_KEYWORDS,
    _MANDI_HI,
    _SCHEME_HI,
)

DEV60_INTENT_QUOTAS: Dict[str, int] = {
    "mandi_price": 18,
    "govt_scheme": 13,
    "weather_forecast": 12,
    "crop_advisory": 9,
    "clarify": 4,
    "out_of_scope": 4,
}


def _extract_domain_entities_from_tool_call(tool_call: Dict[str, Any]) -> List[str]:
    """Derive Devanagari domain_entities list for Layer-1 DEER scoring on Dev-60 clips."""
    ents: List[str] = []
    for key, hi_map in (("crop", _CROP_HI), ("mandi", _MANDI_HI), ("district", _MANDI_HI), ("scheme", _SCHEME_HI)):
        raw = tool_call.get(key)
        if not raw:
            continue
        for item in str(raw).split(","):
            item = item.strip()
            if item in hi_map:
                ents.append(hi_map[item])
    issue = str(tool_call.get("issue") or "").strip()
    if issue and issue in _ISSUE_KEYWORDS:
        ents.append(_ISSUE_KEYWORDS[issue][0])
    # Deduplicate preserving order
    seen = set()
    out: List[str] = []
    for e in ents:
        if e and e not in seen:
            seen.add(e)
            out.append(e)
    return out


def build_dev60_prompts_from_val(
    val_jsonl: Path,
    out_dir: Path,
    train_jsonl: Optional[Path] = None,
    gold_jsonl: Path = DEFAULT_GOLD_JSONL,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Deterministically select 60 stratified validation prompts from P2 `val.jsonl`,
    assert zero overlap with Gold-100 and `train.jsonl`, and write `marwari_dev_60_prompts.jsonl`.
    """
    if sum(DEV60_INTENT_QUOTAS.values()) != 60:
        raise ValueError("DEV60_INTENT_QUOTAS must sum to 60.")

    val_recs = [json.loads(l) for l in val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_guard = GoldLeakageGuard.from_jsonl(gold_jsonl)

    if train_jsonl is None or not Path(train_jsonl).exists():
        raise FileNotFoundError(
            f"Dev-60 builder requires an existing --train-jsonl to audit zero train overlap (got {train_jsonl!r})."
        )
    train_texts = set()
    for line in Path(train_jsonl).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        tr = json.loads(line)
        for fld in ("clean_text", "noisy_asr"):
            v = normalize_devanagari(str(tr.get(fld, "")))
            if v:
                train_texts.add(v)

    # Group eligible non-not_found, non-contaminated validation rows by (intent, difficulty)
    by_intent_diff: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in val_recs:
        clean = str(rec.get("clean_text", "")).strip()
        if not clean:
            continue
        if gold_guard.check(clean)[0]:
            continue
        if normalize_devanagari(clean) in train_texts:
            continue
        intent = str(rec.get("intent", "")).strip()
        diff = str(rec.get("difficulty", "clean_core")).strip()
        by_intent_diff[intent][diff].append(rec)

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    for intent, quota in DEV60_INTENT_QUOTAS.items():
        diff_buckets = by_intent_diff.get(intent, {})
        diffs = sorted(diff_buckets.keys())
        for d in diffs:
            rng.shuffle(diff_buckets[d])
        picked_intent: List[Dict[str, Any]] = []
        cursors = {d: 0 for d in diffs}
        while len(picked_intent) < quota:
            progressed = False
            for d in diffs:
                if len(picked_intent) >= quota:
                    break
                c = cursors[d]
                if c < len(diff_buckets[d]):
                    picked_intent.append(diff_buckets[d][c])
                    cursors[d] = c + 1
                    progressed = True
            if not progressed:
                break
        if len(picked_intent) != quota:
            raise RuntimeError(
                f"Insufficient eligible val rows for intent={intent!r}: needed {quota}, got {len(picked_intent)}"
            )
        selected.extend(picked_intent)

    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = out_dir / "marwari_dev_60_prompts.jsonl"
    dev_rows: List[Dict[str, Any]] = []

    for idx, rec in enumerate(selected, start=1):
        clip_id = f"dev_{idx:03d}"
        tc = dict(rec["tool_call"])
        intent = str(tc["intent"])
        expected_slots = {k: v for k, v in tc.items() if k != "intent"}
        dev_rows.append(
            {
                "id": clip_id,
                "source_val_id": str(rec["id"]),
                "split": "dev60_val",
                "intent": intent,
                "difficulty": str(rec.get("difficulty", "clean_core")),
                "transcript_marwari": str(rec["clean_text"]),
                "p2_synthetic_noisy": str(rec.get("noisy_asr", "")),
                "expected_slots": expected_slots,
                "domain_entities": _extract_domain_entities_from_tool_call(tc),
                "english_gloss": f"Dev-60 val ({intent}, {rec.get('scenario_group', '')})",
                "speaker_id": "pending",
                "audio_file": f"audio/{clip_id}.wav",
            }
        )

    prompts_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_rows) + "\n",
        encoding="utf-8",
    )

    # Independent final audit of actual Gold-100 & train overlaps over the written 60 prompts
    gold_hits = sum(1 for r in dev_rows if gold_guard.check(r["transcript_marwari"])[0])
    train_hits = sum(1 for r in dev_rows if normalize_devanagari(r["transcript_marwari"]) in train_texts)
    if gold_hits > 0 or train_hits > 0:
        raise RuntimeError(f"Dev-60 final leakage audit failed: gold_hits={gold_hits}, train_hits={train_hits}")

    intent_counts = dict(sorted(Counter(r["intent"] for r in dev_rows).items()))
    diff_counts = dict(sorted(Counter(r["difficulty"] for r in dev_rows).items()))
    meta = {
        "prompts_jsonl": str(prompts_path),
        "count": len(dev_rows),
        "seed": seed,
        "source_val_filename": Path(val_jsonl).name,
        "source_train_filename": Path(train_jsonl).name,
        "intents": intent_counts,
        "difficulties": diff_counts,
        "gold_leakage_hits": gold_hits,
        "train_overlap_hits": train_hits,
        "sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        "canonical_items_sha256": hashlib.sha256(
            "\n".join(f"{r['id']}\t{r['transcript_marwari']}" for r in sorted(dev_rows, key=lambda x: x["id"])).encode("utf-8")
        ).hexdigest(),
        "local_recorder_cmd": (
            f".venv/bin/python -m src.data.gold_recorder_app "
            f"--jsonl {prompts_path} --repo Ved-iitm/marwari-farmer-voice-dev-60"
        ),
    }
    (out_dir / "dev60_manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return meta


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build stratified Dev-60 validation prompt kit from P2 val.jsonl.")
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--gold-jsonl", type=Path, default=DEFAULT_GOLD_JSONL)
    parser.add_argument("--output-dir", type=Path, default=Path("dev60_eval_kit"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    meta = build_dev60_prompts_from_val(
        val_jsonl=args.val_jsonl,
        out_dir=args.output_dir,
        train_jsonl=args.train_jsonl,
        gold_jsonl=args.gold_jsonl,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
