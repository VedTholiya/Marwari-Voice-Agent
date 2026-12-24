"""Count paired changes in exact tool-call matches. Read local JSONL, print JSON."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def finite_number(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


ACTION_INTENTS = {"mandi_price", "weather_forecast", "govt_scheme", "crop_advisory"}
NON_ACTIONS = {"clarify": "asked", "out_of_scope": "declined"}


def canonical_call(value, field):
    if value is None and field != "gold":
        return None
    if not isinstance(value, dict):
        raise ValueError(f"expected a {field} call object")
    if "intent" in value:
        intent = value["intent"]
        if not isinstance(intent, str) or intent not in ACTION_INTENTS | NON_ACTIONS.keys():
            raise ValueError(f"unknown {field} intent")
        if "name" in value or "arguments" in value:
            raise ValueError(f"mixed {field} call formats")
    elif not (
        set(value) == {"name", "arguments"}
        and isinstance(value["name"], str)
        and value["name"].strip()
        and isinstance(value["arguments"], dict)
    ):
        raise ValueError(f"invalid {field} call (expected intent and slots)")
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def outcome(value, predicted, gold):
    if predicted is None:
        return "invalid"
    if value.get("intent") in NON_ACTIONS:
        return NON_ACTIONS[value["intent"]]
    if value.get("name") == "ask_clarification":
        return "asked"
    return "correct" if predicted == gold else "wrong"


def policy(counts):
    n = sum(counts.values())
    attempted = counts["correct"] + counts["wrong"]
    return {
        "attempted_calls": attempted,
        "wrong_calls": counts["wrong"],
        "asked": counts["asked"],
        "declined": counts["declined"],
        "invalid": counts["invalid"],
        "coverage_pct": round(100 * attempted / n, 4),
        "error_among_attempts_pct": (
            round(100 * counts["wrong"] / attempted, 4) if attempted else None
        ),
    }


def score(lines):
    seen = set()
    lost, recovered = [], []
    both_correct = both_wrong = 0
    clean_counts, asr_counts = Counter(), Counter()
    for line_num, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(
                raw, object_pairs_hook=unique_keys,
                parse_constant=finite_number, parse_float=finite_number
            )
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            key = row["id"]
            if not isinstance(key, str) or not key.strip() or key != key.strip():
                raise ValueError("id must be text without outer whitespace")
            if key in seen:
                raise ValueError("duplicate id")
            seen.add(key)
            gold, clean, asr = (
                canonical_call(row[col], col) for col in ("gold", "clean", "asr")
            )
            if outcome(row["gold"], gold, gold) != "correct":
                raise ValueError("expected an answerable request with a concrete gold call")
            for call in (row["clean"], row["asr"]):
                if call is not None and ("intent" in call) != ("intent" in row["gold"]):
                    raise ValueError("use the same call format across each pair")
        except (ValueError, KeyError) as exc:
            raise ValueError(f"line {line_num}: {exc}") from exc
        clean_counts[outcome(row["clean"], clean, gold)] += 1
        asr_counts[outcome(row["asr"], asr, gold)] += 1
        if clean == gold and asr == gold:
            both_correct += 1
        elif clean == gold:
            lost.append(key)
        elif asr == gold:
            recovered.append(key)
        else:
            both_wrong += 1

    n = len(seen)
    if n == 0:
        raise ValueError("input contains no pairs")
    clean_n = both_correct + len(lost)
    asr_n = both_correct + len(recovered)
    return {
        "pairs": n,
        "clean_correct": clean_n,
        "asr_correct": asr_n,
        "clean_accuracy_pct": round(100 * clean_n / n, 4),
        "asr_accuracy_pct": round(100 * asr_n / n, 4),
        "clean_minus_asr_pp": round(100 * (clean_n - asr_n) / n, 4),
        "both_correct": both_correct,
        "neither_exact": both_wrong,
        "clean_policy": policy(clean_counts),
        "asr_policy": policy(asr_counts),
        "lost_count": len(lost),
        "recovered_count": len(recovered),
        "lost_ids": lost,
        "recovered_ids": recovered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="UTF-8 JSONL with id, gold, clean, asr")
    args = parser.parse_args()
    try:
        with args.pairs.open(encoding="utf-8-sig") as stream:
            result = score(stream)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
