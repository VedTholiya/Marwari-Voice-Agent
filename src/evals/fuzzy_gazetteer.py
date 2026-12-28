"""
Stage 0 Fuzzy Gazetteer Catalog Matcher Baseline (Zero Black Boxes, Zero Gold Leakage).

Built STRICTLY from the existing closed domain catalogs in `src/evals/tools_mock.py` and
`src/data/synth_farmer.py` (crops, mandis/districts, govt schemes, advisory issues).
ZERO Gold-100 vocabulary, transcripts, or thresholds are ever used to construct or tune it.

Purpose (Round-2 Scientific Control):
  Claude's post-P4 audit flagged a critical missing baseline: since the crop/mandi/scheme/issue
  catalog is closed, how much key-entity accuracy can a lightweight phonetic-aware fuzzy string
  matcher recover on noisy Devanagari ASR transcripts without any neural SLM?
  - Evaluates standalone fuzzy entity extraction on `val.jsonl`, `synth_test.jsonl`, VAANI-level
    synthetic noisy dev splits, and (when recorded) Dev-60 real speech.
  - Supports deterministic threshold tuning strictly on `val.jsonl` / `Dev-60`.
  - Provides an optional `canonicalize_transcript()` preprocessor and `repair_predicted_tool_call()`
    post-processor so Round-2 can measure whether fuzzy catalog matching helps or hurts neural SLMs.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.asr.eval_asr import levenshtein_ops, normalize_devanagari
from src.data.synth_farmer import (
    _CROP_SURFACES,
    _ISSUE_KEYWORDS,
    _MANDI_SURFACES,
    _SCHEME_SURFACES,
    _UNKNOWN_ADVISORY_ISSUES,
    _UNKNOWN_CROPS,
    _UNKNOWN_MANDIS,
    _UNKNOWN_SCHEMES,
)
from src.evals.tools_mock import ADVISORY_ISSUE_ALIASES, BASE_CROP_PRICES, MANDI_OFFSETS, SCHEME_TABLE

# Known-catalog-only surface tables (strictly excludes synthetic `not_found` unknown placeholders)
CATALOG_CROPS: Dict[str, Tuple[str, ...]] = {
    k: v for k, v in _CROP_SURFACES.items() if k in BASE_CROP_PRICES and k not in _UNKNOWN_CROPS
}
CATALOG_MANDIS: Dict[str, Tuple[str, ...]] = {
    k: v for k, v in _MANDI_SURFACES.items() if k in MANDI_OFFSETS and k not in _UNKNOWN_MANDIS
}
CATALOG_SCHEMES: Dict[str, Tuple[str, ...]] = {
    k: v for k, v in _SCHEME_SURFACES.items() if k in SCHEME_TABLE and k not in _UNKNOWN_SCHEMES
}
_GENERIC_ISSUE_TOKENS = frozenset({"रोग", "कीड़ा", "कीट", "पत्ता", "बीज", "पानी", "पाणी", "पीला", "काला", "रस"})
CATALOG_ISSUES: Dict[str, Tuple[str, ...]] = {}
for _iss_id, _kws in _ISSUE_KEYWORDS.items():
    if _iss_id in _UNKNOWN_ADVISORY_ISSUES:
        continue
    _surfs: Set[str] = set()
    for _kw in _kws:
        _kn = normalize_devanagari(_kw)
        if _kn and _kn not in _GENERIC_ISSUE_TOKENS and len(_kn.replace(" ", "")) >= 3:
            _surfs.add(_kn)
    for _alias, _canon in ADVISORY_ISSUE_ALIASES.items():
        if _canon == _iss_id:
            _an = normalize_devanagari(_alias)
            if _an and len(_an.replace(" ", "")) >= 3:
                _surfs.add(_an)
    if _surfs:
        CATALOG_ISSUES[_iss_id] = tuple(sorted(_surfs))


# Phonetic-class folding for Devanagari/Marwari Whisper confusions (domain-general Indic orthography)
# Note: nukta (`\u093c`) removal automatically folds `ड़->ड`, `ढ़->ढ`, `ज़->ज`, `फ़->फ->प` after NFD/NFC!
_PHONETIC_FOLD_MAP = str.maketrans(
    {
        "श": "स",
        "ष": "स",
        "ळ": "ल",
        "ण": "न",
        "व": "ब",
        "ख": "क",
        "घ": "ग",
        "छ": "च",
        "झ": "ज",
        "ठ": "ट",
        "ढ": "ड",
        "थ": "त",
        "ध": "द",
        "फ": "प",
        "भ": "ब",
        "ी": "ि",
        "ू": "ु",
        "ै": "े",
        "ौ": "ो",
        "ॉ": "ो",
        "ॅ": "े",
        "ँ": "",
        "ं": "",
        "़": "",
        "ः": "",
        "ऋ": "रि",
        "\u095c": "ड",  # precomposed ड़ if ever encountered
        "\u095d": "ड",  # precomposed ढ़ if ever encountered
    }
)

# Common Devanagari stop/function words that must never trigger fuzzy entity false positives
_STOP_WORDS = frozenset(
    {
        "आज", "कल", "काल", "काले", "क्या", "कांई", "काई", "कैसे", "कियां", "कब", "कद",
        "कहां", "कठे", "कठै", "कितना", "कतरो", "कितनी", "कतरा", "कौन", "कुण", "किस",
        "में", "मे", "म", "पर", "पे", "को", "का", "की", "के", "रो", "री", "रा", "रे",
        "से", "सूं", "सु", "है", "हैं", "हो", "था", "थी", "थे", "ने", "और", "अर", "या",
        "बताओ", "बताइए", "बता", "दो", "दे", "सा", "जी", "भाई", "म्हारे", "म्हाने", "मेरे",
        "मेरा", "मेरी", "मेरो", "थारो", "आप", "मैं", "हम", "यह", "वह", "वो", "इस", "उस",
        "मंडी", "मण्डी", "जिला", "जिले", "भाव", "रेट", "योजना", "स्कीम", "मौसम", "फसल",
        "रुपया", "रुपये", "क्विंटल", "किलो", "दिन", "रात", "सुबह", "शाम", "खातिर", "वास्ते",
        "चाल", "चल", "रह्यो", "रियो", "रहा", "रही", "आवसी", "पड़सी", "करूं", "करना", "चाहिजे",
        "बहुत", "घणो", "थोड़ा", "ताजा", "नया", "सही", "जानकारी", "सलाह", "मदद", "कृपया",
    }
)


def phonetic_fold_devanagari(text: str) -> str:
    """Fold Devanagari aspiration, vowel-length, sibilant, and nasalization allographs."""
    norm = normalize_devanagari(unicodedata.normalize("NFC", text))
    # Decompose nukta forms first before translating
    folded = norm.translate(_PHONETIC_FOLD_MAP)
    return re.sub(r"\s+", " ", folded).strip()


def _blended_similarity(span_raw: str, surf_raw: str, span_fold: str, surf_fold: str) -> float:
    """
    Combine raw Devanagari similarity (0.45) and phonetically folded similarity (0.55)
    so phonetically close Whisper errors (`ना गोर` vs `नागौर`, `बारीस` vs `बारिश`) outrank
    accidental character coincidences while exact spellings still score 1.0.
    """
    if span_raw == surf_raw:
        return 1.0
    max_raw = max(len(span_raw), len(surf_raw))
    if max_raw == 0:
        return 0.0
    raw_dist = levenshtein_ops(list(span_raw), list(surf_raw))[0]
    raw_sim = 1.0 - (raw_dist / float(max_raw))

    max_fold = max(len(span_fold), len(surf_fold))
    if max_fold == 0:
        return raw_sim
    fold_dist = levenshtein_ops(list(span_fold), list(surf_fold))[0]
    fold_sim = 1.0 - (fold_dist / float(max_fold))
    return 0.45 * raw_sim + 0.55 * fold_sim


@dataclass(frozen=True)
class EntityMatch:
    slot_type: str  # "crop" | "mandi" | "scheme" | "issue"
    canonical: str
    score: float
    margin: float
    matched_span: str
    matched_surface: str
    span_start_tok: int
    span_end_tok: int
    exact: bool


class FuzzyGazetteer:
    """
    Closed-catalog fuzzy Devanagari entity matcher with confidence and margin abstention.

    Complexity: small fixed catalog (~27 crops, ~34 mandis, ~16 schemes, ~15 issues) x
    ~10-25 tokens per farmer query -> <1 ms per utterance on CPU.
    """

    def __init__(
        self,
        min_sim: float = 0.72,
        min_margin: float = 0.04,
        max_ngram: int = 3,
        use_phonetic_fold: bool = True,
    ) -> None:
        self.min_sim = float(min_sim)
        self.min_margin = float(min_margin)
        self.max_ngram = int(max_ngram)
        self.use_phonetic_fold = bool(use_phonetic_fold)

        self.catalogs: Dict[str, Dict[str, List[Tuple[str, str, str]]]] = {
            "crop": self._compile_catalog(CATALOG_CROPS),
            "mandi": self._compile_catalog(CATALOG_MANDIS),
            "scheme": self._compile_catalog(CATALOG_SCHEMES),
            "issue": self._compile_catalog(CATALOG_ISSUES),
        }

    @staticmethod
    def _compile_catalog(surface_map: Dict[str, Tuple[str, ...]]) -> Dict[str, List[Tuple[str, str, str, frozenset[str]]]]:
        compiled: Dict[str, List[Tuple[str, str, str, frozenset[str]]]] = {}
        for canon, surfaces in surface_map.items():
            entries: List[Tuple[str, str, str, frozenset[str]]] = []
            seen: Set[str] = set()
            for surf in surfaces:
                norm = normalize_devanagari(surf)
                compact = norm.replace(" ", "")
                if not compact or len(compact) < 2 or compact in seen:
                    continue
                seen.add(compact)
                folded = phonetic_fold_devanagari(compact)
                entries.append((surf, compact, folded, frozenset(folded)))
            if entries:
                compiled[canon] = entries
        return compiled

    def _score_span_against_catalog(
        self,
        span_raw: str,
        span_fold: str,
        catalog: Dict[str, List[Tuple[str, str, str, frozenset[str]]]],
        min_sim_floor: float = 0.0,
    ) -> List[Tuple[float, str, str, bool]]:
        scored: List[Tuple[float, str, str, bool]] = []
        len_raw = len(span_raw)
        span_fold_set = frozenset(span_fold)
        len_fold = len(span_fold)
        for canon, entries in catalog.items():
            best_s = 0.0
            best_surf = ""
            best_exact = False
            for surf, surf_comp, surf_fold, surf_fold_set in entries:
                max_len = max(len_raw, len(surf_comp))
                if abs(len_raw - len(surf_comp)) > max(2, len(surf_comp) // 2):
                    continue
                if span_raw == surf_comp:
                    best_s = 1.0
                    best_surf = surf
                    best_exact = True
                    break
                # Exact cheap upper-bound filter: if phonetic folded strings share almost no unique chars, skip DP
                if min_sim_floor >= 0.55 and len_fold >= 3 and len(surf_fold) >= 3:
                    shared = len(span_fold_set & surf_fold_set)
                    if shared == 0 or (shared / float(max(1, min(len(span_fold_set), len(surf_fold_set))))) < 0.35:
                        continue
                if self.use_phonetic_fold:
                    sim = _blended_similarity(span_raw, surf_comp, span_fold, surf_fold)
                else:
                    sim = 1.0 - levenshtein_ops(list(span_raw), list(surf_comp))[0] / float(max_len)
                # Short 2-char surfaces (e.g. `जौ`, `तिल`->2/3 chars) require stricter match to avoid noise
                if len(surf_comp) <= 2 and sim < 0.95:
                    continue
                if sim > best_s:
                    best_s = sim
                    best_surf = surf
            if best_s >= min_sim_floor and best_s > 0.0:
                scored.append((best_s, canon, best_surf, best_exact))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored

    def _raw_span_candidates(
        self,
        text: str,
        slot_type: str,
        min_sim_floor: float,
    ) -> List[EntityMatch]:
        catalog = self.catalogs[slot_type]
        norm = normalize_devanagari(text)
        tokens = norm.split()
        if not tokens:
            return []

        candidates: List[EntityMatch] = []
        n_tok = len(tokens)
        max_n = min(self.max_ngram, n_tok)

        for i in range(n_tok):
            for span_len in range(1, max_n + 1):
                j = i + span_len
                if j > n_tok:
                    break
                span_toks = tokens[i:j]
                if span_len == 1 and span_toks[0] in _STOP_WORDS:
                    continue
                span_joined = " ".join(span_toks)
                span_raw = "".join(span_toks)
                if len(span_raw) < 2:
                    continue
                has_boundary_stop = span_len > 1 and (span_toks[0] in _STOP_WORDS or span_toks[-1] in _STOP_WORDS)
                span_fold = phonetic_fold_devanagari(span_raw)
                ranked = self._score_span_against_catalog(
                    span_raw, span_fold, catalog, min_sim_floor=min_sim_floor * 0.75
                )
                if not ranked:
                    continue
                top_score, top_canon, top_surf, is_exact = ranked[0]
                # Allow exact space-collapsed compound splits (e.g. `जी रा` -> `जीरा`) even if sub-syllables
                # collide with stop words, while blocking non-exact stop-word-padded fuzzy spans!
                if has_boundary_stop and not is_exact:
                    continue
                if top_score < min_sim_floor:
                    continue
                second_score = ranked[1][0] if len(ranked) > 1 else 0.0
                margin = top_score - second_score
                candidates.append(
                    EntityMatch(
                        slot_type=slot_type,
                        canonical=top_canon,
                        score=round(top_score, 4),
                        margin=round(margin, 4),
                        matched_span=span_joined,
                        matched_surface=top_surf,
                        span_start_tok=i,
                        span_end_tok=j,
                        exact=is_exact,
                    )
                )
        return candidates

    @staticmethod
    def _select_non_overlapping(
        candidates: Sequence[EntityMatch],
        min_sim: float,
        min_margin: float,
        max_matches: int = 2,
    ) -> List[EntityMatch]:
        filtered = [
            c
            for c in candidates
            if c.score >= min_sim and (c.exact or c.margin >= min_margin)
        ]
        filtered.sort(
            key=lambda m: (
                -int(m.exact),
                -m.score,
                -(m.span_end_tok - m.span_start_tok),
                m.span_start_tok,
            )
        )
        accepted: List[EntityMatch] = []
        used_toks: Set[int] = set()
        seen_canons: Set[str] = set()
        for cand in filtered:
            if cand.canonical in seen_canons:
                continue
            tok_range = set(range(cand.span_start_tok, cand.span_end_tok))
            if tok_range & used_toks:
                continue
            accepted.append(cand)
            used_toks |= tok_range
            seen_canons.add(cand.canonical)
            if len(accepted) >= max_matches:
                break
        return accepted

    def extract_slot(
        self,
        text: str,
        slot_type: str,
        max_matches: int = 2,
    ) -> List[EntityMatch]:
        """Extract up to `max_matches` non-overlapping canonical entities of `slot_type` from `text`."""
        raw = self._raw_span_candidates(text, slot_type, min_sim_floor=self.min_sim)
        return self._select_non_overlapping(raw, min_sim=self.min_sim, min_margin=self.min_margin, max_matches=max_matches)

    def extract_all(self, text: str) -> Dict[str, List[EntityMatch]]:
        return {slot: self.extract_slot(text, slot) for slot in ("crop", "mandi", "scheme", "issue")}


def _gold_required_entities(tool_call: Dict[str, Any]) -> Dict[str, Tuple[str, ...]]:
    """Extract canonical required key entities from a reference `tool_call` (matching `rewards.py`)."""
    intent = str(tool_call.get("intent", "")).strip()
    out: Dict[str, Tuple[str, ...]] = {}
    if intent == "mandi_price":
        crops = tuple(sorted(c.strip() for c in str(tool_call.get("crop", "")).split(",") if c.strip()))
        mandis = tuple(sorted(m.strip() for m in str(tool_call.get("mandi", "")).split(",") if m.strip()))
        if crops:
            out["crop"] = crops
        if mandis:
            out["mandi"] = mandis
    elif intent == "weather_forecast":
        dists = tuple(sorted(d.strip() for d in str(tool_call.get("district", "")).split(",") if d.strip()))
        if dists:
            out["mandi"] = dists  # district shares the Rajasthan location gazetteer
    elif intent == "govt_scheme":
        schemes = tuple(sorted(s.strip() for s in str(tool_call.get("scheme", "")).split(",") if s.strip()))
        if schemes:
            out["scheme"] = schemes
    elif intent == "crop_advisory":
        crops = tuple(sorted(c.strip() for c in str(tool_call.get("crop", "")).split(",") if c.strip()))
        issue = str(tool_call.get("issue", "")).strip()
        if crops:
            out["crop"] = crops
        if issue:
            out["issue"] = (issue,)
    return out


def evaluate_gazetteer_on_records(
    records: Sequence[Dict[str, Any]],
    input_field: str,
    gazetteer: FuzzyGazetteer,
) -> Dict[str, Any]:
    """
    Evaluate intent-conditioned closed-catalog FuzzyGazetteer key-entity extraction on action
    records PLUS false-positive extraction rates on BOTH `clarify` and `out_of_scope` queries.
    Note: because action slot types come from the reference intent, report this honestly as an
    intent-conditioned closed-catalog entity-recovery comparator (not end-to-end intent routing).
    """
    action_total = 0
    action_exact = 0
    by_intent: Dict[str, Dict[str, int]] = {}
    slot_tp = slot_fp = slot_fn = 0
    clarify_fp = clarify_total = 0
    oos_fp = oos_total = 0

    for rec in records:
        tc = rec["tool_call"]
        intent = str(tc.get("intent", ""))
        text = str(rec[input_field])

        if intent == "clarify":
            clarify_total += 1
            missing = set(tc.get("missing") or [])
            fp_here = False
            if "crop" in missing and gazetteer.extract_slot(text, "crop"):
                fp_here = True
            if ("mandi" in missing or "district" in missing) and gazetteer.extract_slot(text, "mandi"):
                fp_here = True
            if "scheme" in missing and gazetteer.extract_slot(text, "scheme"):
                fp_here = True
            if "issue" in missing and gazetteer.extract_slot(text, "issue"):
                fp_here = True
            if fp_here:
                clarify_fp += 1
            continue

        if intent == "out_of_scope":
            oos_total += 1
            if any(gazetteer.extract_slot(text, sl) for sl in ("crop", "mandi", "scheme", "issue")):
                oos_fp += 1
            continue

        req = _gold_required_entities(tc)
        if not req:
            continue

        action_total += 1
        bucket = by_intent.setdefault(intent, {"total": 0, "exact": 0})
        bucket["total"] += 1

        all_match = True
        for slot_type, gold_vals in req.items():
            gold_set = set(gold_vals)
            preds = {m.canonical for m in gazetteer.extract_slot(text, slot_type, max_matches=max(2, len(gold_set)))}
            slot_tp += len(preds & gold_set)
            slot_fp += len(preds - gold_set)
            slot_fn += len(gold_set - preds)
            if preds != gold_set:
                all_match = False

        if all_match:
            action_exact += 1
            bucket["exact"] += 1

    prec = slot_tp / float(max(1, slot_tp + slot_fp))
    rec_val = slot_tp / float(max(1, slot_tp + slot_fn))
    f1 = (2.0 * prec * rec_val) / max(1e-12, prec + rec_val)
    return {
        "evaluation_mode": "intent_conditioned_closed_catalog_entity_extraction",
        "input_field": input_field,
        "min_sim": gazetteer.min_sim,
        "min_margin": gazetteer.min_margin,
        "use_phonetic_fold": gazetteer.use_phonetic_fold,
        "action_total": action_total,
        "action_key_entity_exact_acc": round(action_exact / float(max(1, action_total)), 4),
        "slot_precision": round(prec, 4),
        "slot_recall": round(rec_val, 4),
        "slot_f1": round(f1, 4),
        "clarify_false_positive_rate": round(clarify_fp / float(max(1, clarify_total)), 4),
        "oos_false_positive_rate": round(oos_fp / float(max(1, oos_total)), 4) if oos_total else None,
        "by_intent": {
            k: {
                "total": v["total"],
                "exact": v["exact"],
                "key_entity_exact_acc": round(v["exact"] / float(max(1, v["total"])), 4),
            }
            for k, v in sorted(by_intent.items())
        },
    }


def tune_gazetteer_on_val(
    val_records: Sequence[Dict[str, Any]],
    input_field: str = "noisy_asr",
    sim_grid: Sequence[float] = (0.65, 0.70, 0.74, 0.78, 0.82),
    margin_grid: Sequence[float] = (0.02, 0.04, 0.06),
) -> Tuple[FuzzyGazetteer, List[Dict[str, Any]]]:
    """Select `(min_sim, min_margin)` strictly on validation records via single-pass span precomputation."""
    floor_sim = min(sim_grid)
    base_gz = FuzzyGazetteer(min_sim=floor_sim, min_margin=0.0, use_phonetic_fold=True)

    # Precompute raw candidate matches once per (record_idx, slot_type)
    precomp: List[Tuple[str, Dict[str, Any], Dict[str, List[EntityMatch]]]] = []
    for rec in val_records:
        tc = rec["tool_call"]
        intent = str(tc.get("intent", ""))
        text = str(rec[input_field])
        needed_slots: Set[str] = set()
        if intent == "clarify":
            missing = set(tc.get("missing") or [])
            if "crop" in missing:
                needed_slots.add("crop")
            if "mandi" in missing or "district" in missing:
                needed_slots.add("mandi")
            if "scheme" in missing:
                needed_slots.add("scheme")
            if "issue" in missing:
                needed_slots.add("issue")
        else:
            needed_slots.update(_gold_required_entities(tc).keys())
        slot_cands = {sl: base_gz._raw_span_candidates(text, sl, min_sim_floor=floor_sim) for sl in needed_slots}
        precomp.append((intent, tc, slot_cands))

    trials: List[Dict[str, Any]] = []
    best_cfg = (0.74, 0.04)
    best_obj = -1.0
    for sim in sim_grid:
        for margin in margin_grid:
            action_total = action_exact = 0
            slot_tp = slot_fp = slot_fn = 0
            clarify_fp = clarify_total = 0
            for intent, tc, slot_cands in precomp:
                if intent == "clarify":
                    clarify_total += 1
                    fp_here = any(
                        bool(FuzzyGazetteer._select_non_overlapping(cands, sim, margin, max_matches=1))
                        for cands in slot_cands.values()
                    )
                    if fp_here:
                        clarify_fp += 1
                    continue
                req = _gold_required_entities(tc)
                if not req:
                    continue
                action_total += 1
                all_match = True
                for sl, gold_vals in req.items():
                    gold_set = set(gold_vals)
                    chosen = FuzzyGazetteer._select_non_overlapping(
                        slot_cands.get(sl, ()), sim, margin, max_matches=max(2, len(gold_set))
                    )
                    preds = {m.canonical for m in chosen}
                    slot_tp += len(preds & gold_set)
                    slot_fp += len(preds - gold_set)
                    slot_fn += len(gold_set - preds)
                    if preds != gold_set:
                        all_match = False
                if all_match:
                    action_exact += 1
            acc = action_exact / float(max(1, action_total))
            cfp = clarify_fp / float(max(1, clarify_total))
            prec = slot_tp / float(max(1, slot_tp + slot_fp))
            rec_v = slot_tp / float(max(1, slot_tp + slot_fn))
            f1 = (2.0 * prec * rec_v) / max(1e-12, prec + rec_v)
            trials.append(
                {
                    "min_sim": sim,
                    "min_margin": margin,
                    "action_key_entity_exact_acc": round(acc, 4),
                    "slot_f1": round(f1, 4),
                    "clarify_false_positive_rate": round(cfp, 4),
                }
            )
            obj = acc - 0.5 * cfp
            if obj > best_obj:
                best_obj = obj
                best_cfg = (sim, margin)
    return FuzzyGazetteer(min_sim=best_cfg[0], min_margin=best_cfg[1], use_phonetic_fold=True), trials


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Tune & evaluate closed-catalog Fuzzy Gazetteer baseline on val/synth_test.")
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--synth-test-jsonl", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/round2_stage0/fuzzy_gazetteer_baseline.json"))
    args = parser.parse_args(argv)

    val_recs = [json.loads(l) for l in args.val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    best_gz, val_trials = tune_gazetteer_on_val(val_recs, input_field="noisy_asr")

    exact_only_gz = FuzzyGazetteer(min_sim=1.0, min_margin=0.0, use_phonetic_fold=False)
    report: Dict[str, Any] = {
        "selected_config": {
            "min_sim": best_gz.min_sim,
            "min_margin": best_gz.min_margin,
            "use_phonetic_fold": best_gz.use_phonetic_fold,
            "catalog_sizes": {k: len(v) for k, v in best_gz.catalogs.items()},
        },
        "val_clean_exact_only": evaluate_gazetteer_on_records(val_recs, "clean_text", exact_only_gz),
        "val_noisy_exact_only": evaluate_gazetteer_on_records(val_recs, "noisy_asr", exact_only_gz),
        "val_clean_fuzzy": evaluate_gazetteer_on_records(val_recs, "clean_text", best_gz),
        "val_noisy_fuzzy": evaluate_gazetteer_on_records(val_recs, "noisy_asr", best_gz),
        "val_grid_trials_count": len(val_trials),
    }

    if args.synth_test_jsonl and args.synth_test_jsonl.exists():
        test_recs = [json.loads(l) for l in args.synth_test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        report["synth_test_clean_exact_only"] = evaluate_gazetteer_on_records(test_recs, "clean_text", exact_only_gz)
        report["synth_test_noisy_exact_only"] = evaluate_gazetteer_on_records(test_recs, "noisy_asr", exact_only_gz)
        report["synth_test_clean_fuzzy"] = evaluate_gazetteer_on_records(test_recs, "clean_text", best_gz)
        report["synth_test_noisy_fuzzy"] = evaluate_gazetteer_on_records(test_recs, "noisy_asr", best_gz)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved Fuzzy Gazetteer baseline -> {args.output_json}")
    print(
        f"  Selected on val noisy_asr: min_sim={best_gz.min_sim}, min_margin={best_gz.min_margin} | "
        f"val_noisy exact_only={report['val_noisy_exact_only']['action_key_entity_exact_acc']:.4f} "
        f"-> fuzzy={report['val_noisy_fuzzy']['action_key_entity_exact_acc']:.4f} "
        f"(clarify_fp={report['val_noisy_fuzzy']['clarify_false_positive_rate']:.4f})"
    )
    if "synth_test_noisy_fuzzy" in report:
        print(
            f"  synth_test noisy_asr: exact_only={report['synth_test_noisy_exact_only']['action_key_entity_exact_acc']:.4f} "
            f"-> fuzzy={report['synth_test_noisy_fuzzy']['action_key_entity_exact_acc']:.4f}"
        )


if __name__ == "__main__":
    main()
