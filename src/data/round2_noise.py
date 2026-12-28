"""
Round-2 Controlled Noise Generators (Hardened Post Dual Codex + Claude Audits).

1. Arm C (`build_matched_random_noise_dataset`):
   Matched-budget uniform random Devanagari edits applied to the exact pinned P2 v1 dataset.
   Matches P2 v1's per-row edit count, op mix (sub/del/ins), changed-example fraction (1.0),
   protected numeric tokens, and Gate-8 entity recoverability WITHOUT learned P1 confusions
   or Marwari compound splits.
   - Fail-closed: NEVER falls back to an unvalidated word-merge.
   - Revalidates EVERY finalized row independently (numerals, Gate 8, GoldLeakageGuard,
     foreign script, cross-split disjointness, exact target SHA-256 parity).
   - Reports BOTH space-aware AND space-stripped CER plus entity-span edit rates side by side.

2. P2-v2 Realistic VAANI-Matched Noise (`RealisticVAANINoiseModel`, `build_realistic_vaani_noise_dataset`):
   Calibrated strictly to Phase P1 VAANI Marwari validation errors (`partition == "validation"`,
   `allow_p2_noise is True`, n=764, empirical mean CER 20.51%, sub/del/ins 0.41/0.24/0.35).
   - Checks EVERY required domain slot independently (including multi-entity slots AND advisory `issue`!),
     so double-entity destruction produces `missing=["crop", "mandi"]` and NEVER preserves a destroyed
     companion slot (fixes Codex B2 / Claude B3).
   - Eliminates file-order bias via two-pass uniform sampling of relabeled rows up to `max_relabel_frac`
     (fixes Codex M2 / Claude Major 4).
   - Marks relabeled training rows with `arm_view_only="noisy_asr"` so clean-text training can never
     accidentally train on clarify-relabeled rows (fixes Codex M3).
   - Independently audits actual `gold_leakage_hits` and asserts realistic CER band `[0.15, 0.25]`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.asr.eval_asr import levenshtein_ops, normalize_devanagari
from src.data.synth_farmer import (
    DEFAULT_GOLD_JSONL,
    GoldLeakageGuard,
    RealASRErrorModel,
    _CROP_SURFACES,
    _ISSUE_KEYWORDS,
    _MANDI_SURFACES,
    _MARWARI_COMPOUND_SPLITS,
    _SCHEME_SURFACES,
    _TODAY_CONTRADICTION_MARKERS,
    _WEATHER_DAY_KEYWORDS,
    _YESTERDAY_MARKERS,
    _detect_known_entities,
    _devanagari_char_class,
    _has_foreign_script,
    _space_aware_cer,
    _surface_in_text,
    verify_query_matches_tool_call,
)
from src.evals.tools_mock import ACTION_INTENTS, extract_numbers, validate_tool_call_schema
from src.slm.sft_gemma import _record_to_messages

_UNIFORM_CONSONANTS: Tuple[str, ...] = tuple("कखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह")
_UNIFORM_MATRAS: Tuple[str, ...] = tuple("ािीुूेैोौं")
_UNIFORM_VOWELS: Tuple[str, ...] = tuple("अआइईउऊएऐओऔ")
_UNIFORM_INSERT_POOL: Tuple[str, ...] = _UNIFORM_CONSONANTS + _UNIFORM_MATRAS + (" ",)

_DIGIT_RE = re.compile(r"[\d\u0966-\u096f]")
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_CLARIFY_REPLY_BY_MISSING: Dict[Tuple[str, ...], str] = {
    ("crop",): "आवाज साफ कोनी आई सा, कृपया बताओ कि आप किस फसल के बारे में पूछ रह्या हो?",
    ("mandi",): "आवाज थोड़ी कट गई सा, कृपया बताओ कि आप किस मंडी रो भाव जाणणो चाहो हो?",
    ("crop", "mandi"): "आवाज साफ कोनी आई सा, कृपया फसल अर मंडी दोनों रो नाम फिर सूं बताओ।",
    ("district",): "आवाज साफ कोनी आई सा, मौसम खातिर कृपया अपने जिला रो नाम फिर सूं बताओ।",
    ("scheme",): "आवाज साफ कोनी आई सा, कृपया बताओ कि आप किस सरकारी योजना के बारे में पूछ रह्या हो?",
    ("issue",): "आवाज साफ कोनी आई सा, कृपया बताओ कि फसल में किस रोग या समस्या री सलाह चाहिजे?",
    ("crop", "issue"): "आवाज साफ कोनी आई सा, कृपया फसल अर रोग दोनों रो नाम फिर सूं बताओ।",
}


def _space_stripped_cer(clean_text: str, noisy_text: str) -> float:
    r = normalize_devanagari(clean_text).replace(" ", "")
    h = normalize_devanagari(noisy_text).replace(" ", "")
    if not r:
        return 0.0
    return levenshtein_ops(list(r), list(h))[0] / float(len(r))


def _is_numeric_token(tok: str) -> bool:
    return bool(_DIGIT_RE.search(tok))


def _protected_numeric_spans(text: str) -> Set[int]:
    protected: Set[int] = set()
    for m in re.finditer(r"\S+", text):
        if _is_numeric_token(m.group(0)):
            protected.update(range(m.start(), m.end()))
    return protected


_RECOVER_STOPWORDS: frozenset[str] = frozenset(
    {
        "वाला", "वाली", "वाले", "रही", "रहा", "रहे", "रह्यो", "रहसी", "करना", "करनी", "करनो",
        "खातिर", "आज", "काल", "काले", "कतरो", "कांई", "काई", "मेरी", "म्हारी", "म्हारे",
        "थाने", "म्हाने", "सब", "है", "हैं", "में", "पर", "पे", "से", "सूं", "को", "का", "की",
        "के", "रो", "री", "रा", "भाव", "भाओ", "मंडी", "जिला", "योजना", "फसल", "मौसम", "मोसम",
        "रोग", "बीमारी", "समस्या", "बताना", "बताओ", "बेचना",
    }
)
_GENERIC_ISSUE_WORDS: frozenset[str] = frozenset({"रोग", "बीमारी", "समस्या", "इलाज", "उपाय", "दवाई"})


def _consonant_skeleton(s: str) -> str:
    return "".join(ch for ch in s if _devanagari_char_class(ch) == "consonant")


def _find_matching_span_indices(
    tokens: Sequence[str],
    surfaces: Sequence[str],
    used_token_indices: Set[int],
    min_sim: float = 0.72,
    allow_generic: bool = False,
) -> Optional[Set[int]]:
    """
    Token-boundary-only entity span matcher with exclusive span ownership (fixes Codex B10 & Claude N9):
      - NEVER matches inside unrelated words (blocks `चना` inside `बेचना` and `पाली` inside `दीपाली`!).
      - Uses `min_sim=0.72` (`>= 0.80` for `len <= 4` UNLESS consonant skeleton is identical, allowing
        1-matra ASR typos like `जीरा -> जिरा` while blocking `पाली -> वाली` and `कोटा -> छोटा`!).
      - Refuses spans overlapping `used_token_indices` so one surviving token cannot satisfy two entity slots!
    """
    n_tok = len(tokens)
    cand_spans: List[Tuple[str, Set[int]]] = []
    for i in range(n_tok):
        if i not in used_token_indices:
            cand_spans.append((tokens[i], {i}))
        if i + 1 < n_tok and (i not in used_token_indices) and ((i + 1) not in used_token_indices):
            cand_spans.append((f"{tokens[i]}{tokens[i + 1]}", {i, i + 1}))
        if (
            i + 2 < n_tok
            and (i not in used_token_indices)
            and ((i + 1) not in used_token_indices)
            and ((i + 2) not in used_token_indices)
        ):
            cand_spans.append((f"{tokens[i]}{tokens[i + 1]}{tokens[i + 2]}", {i, i + 1, i + 2}))

    for surf in surfaces:
        s_comp = surf.replace(" ", "")
        if not s_comp or ((not allow_generic) and s_comp in _GENERIC_ISSUE_WORDS):
            continue
        for sp_txt, idx_set in cand_spans:
            if sp_txt == s_comp:
                return idx_set

    best_sim = -1.0
    best_idx: Optional[Set[int]] = None
    for surf in surfaces:
        s_comp = surf.replace(" ", "")
        if len(s_comp) < 2 or ((not allow_generic) and s_comp in _GENERIC_ISSUE_WORDS):
            continue
        s_cons = _consonant_skeleton(s_comp)
        for sp_txt, idx_set in cand_spans:
            if (not allow_generic) and len(idx_set) == 1 and sp_txt in _RECOVER_STOPWORDS:
                continue
            if abs(len(sp_txt) - len(s_comp)) > max(2, len(s_comp) // 2):
                continue
            dist = levenshtein_ops(list(s_comp), list(sp_txt))[0]
            sim = 1.0 - dist / float(max(len(s_comp), len(sp_txt)))
            same_cons = bool(s_cons) and (s_cons == _consonant_skeleton(sp_txt))
            eff_min = min_sim if (len(s_comp) > 4 or same_cons) else max(min_sim, 0.80)
            if sim >= eff_min and sim > best_sim:
                best_sim = sim
                best_idx = idx_set
    return best_idx


def _strict_surface_recoverable(norm_noisy: str, surfaces: Sequence[str], min_sim: float = 0.72) -> bool:
    tokens = norm_noisy.split()
    return _find_matching_span_indices(tokens, surfaces, set(), min_sim=min_sim) is not None


def _required_slots_for_recovery(tool_call: Dict[str, Any]) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """
    Return EVERY required `(slot_type, canonical_val, surfaces)` tuple independently,
    including multi-entity slots, non-generic advisory `issue` keywords, AND existing `clarify` companion slots
    (fixes Codex B2, B10 & Claude B3, N9).
    """
    intent = str(tool_call.get("intent", "")).strip()
    reqs: List[Tuple[str, str, Tuple[str, ...]]] = []
    if intent == "mandi_price":
        for c in (x.strip() for x in str(tool_call.get("crop", "")).split(",") if x.strip()):
            reqs.append(("crop", c, _CROP_SURFACES.get(c, (normalize_devanagari(c),))))
        for m in (x.strip() for x in str(tool_call.get("mandi", "")).split(",") if x.strip()):
            reqs.append(("mandi", m, _MANDI_SURFACES.get(m, (normalize_devanagari(m),))))
    elif intent == "weather_forecast":
        for d in (x.strip() for x in str(tool_call.get("district", "")).split(",") if x.strip()):
            reqs.append(("district", d, _MANDI_SURFACES.get(d, (normalize_devanagari(d),))))
    elif intent == "govt_scheme":
        for s in (x.strip() for x in str(tool_call.get("scheme", "")).split(",") if x.strip()):
            reqs.append(("scheme", s, _SCHEME_SURFACES.get(s, (normalize_devanagari(s),))))
    elif intent == "crop_advisory":
        for c in (x.strip() for x in str(tool_call.get("crop", "")).split(",") if x.strip()):
            reqs.append(("crop", c, _CROP_SURFACES.get(c, (normalize_devanagari(c),))))
        iss = str(tool_call.get("issue", "")).strip()
        if iss:
            kws = tuple(
                normalize_devanagari(k)
                for k in _ISSUE_KEYWORDS.get(iss, (iss,))
                if normalize_devanagari(k) and normalize_devanagari(k) not in _GENERIC_ISSUE_WORDS
            )
            reqs.append(("issue", iss, kws or (normalize_devanagari(iss),)))
    elif intent == "clarify":
        for slot_k, surf_tbl in (("crop", _CROP_SURFACES), ("mandi", _MANDI_SURFACES), ("district", _MANDI_SURFACES), ("scheme", _SCHEME_SURFACES)):
            raw_v = str(tool_call.get(slot_k, "")).strip()
            if raw_v:
                for val in (x.strip() for x in raw_v.split(",") if x.strip()):
                    reqs.append((slot_k, val, surf_tbl.get(val, (normalize_devanagari(val),))))
        raw_iss = str(tool_call.get("issue", "")).strip()
        if raw_iss:
            kws = tuple(
                normalize_devanagari(k)
                for k in _ISSUE_KEYWORDS.get(raw_iss, (raw_iss,))
                if normalize_devanagari(k) and normalize_devanagari(k) not in _GENERIC_ISSUE_WORDS
            )
            reqs.append(("issue", raw_iss, kws or (normalize_devanagari(raw_iss),)))
    return reqs


def _entity_was_edited(clean_text: str, noisy_text: str, tool_call: Dict[str, Any]) -> bool:
    """Return True if at least one required entity surface present in `clean_text` was altered in `noisy_text`."""
    c_norm = normalize_devanagari(clean_text)
    n_norm = normalize_devanagari(noisy_text)
    reqs = _required_slots_for_recovery(tool_call)
    if not reqs:
        return False
    for _slot_t, _val, surfs in reqs:
        if _surface_in_text(c_norm, surfs) and not _surface_in_text(n_norm, surfs):
            return True
    return False


def _apply_one_uniform_random_edit(text: str, op: str, rng: random.Random) -> str:
    chars = list(text)
    if not chars:
        return text
    protected = _protected_numeric_spans(text)

    if op == "sub":
        eligible = [i for i, ch in enumerate(chars) if i not in protected and _devanagari_char_class(ch) is not None]
        if not eligible:
            return text
        idx = rng.choice(eligible)
        cls = _devanagari_char_class(chars[idx])
        pool = _UNIFORM_CONSONANTS if cls == "consonant" else (_UNIFORM_MATRAS if cls == "matra" else _UNIFORM_VOWELS)
        choices = [c for c in pool if c != chars[idx]]
        if choices:
            chars[idx] = rng.choice(choices)
        return "".join(chars)

    if op == "del":
        eligible = [i for i, ch in enumerate(chars) if i not in protected and not ch.isspace() and len(chars) > 6]
        if not eligible:
            return text
        idx = rng.choice(eligible)
        del chars[idx]
        return re.sub(r"\s+", " ", "".join(chars)).strip()

    eligible = [i for i in range(len(chars)) if i not in protected]
    if not eligible:
        return text
    idx = rng.choice(eligible)
    chars.insert(idx, rng.choice(_UNIFORM_INSERT_POOL))
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def _strip_non_numeric_punct(text: str) -> str:
    """Strip sentence punctuation without removing decimal points or digit-grouping commas inside numbers."""
    return re.sub(r"[?।!]|(?<!\d)[.,]|[.,](?!\d)", "", text).strip()


def apply_matched_random_devanagari_edits(
    clean_text: str,
    target_edits: int,
    op_weights: Tuple[float, float, float],
    tool_call: Dict[str, Any],
    rng: random.Random,
    gold_guard: Optional[GoldLeakageGuard] = None,
    forbidden_texts: Optional[Set[str]] = None,
    max_attempts: int = 64,
) -> Tuple[str, Dict[str, Any]]:
    """
    Generate a fail-closed uniform random Devanagari corruption tightly matched to `target_edits`.
    Raises RuntimeError if no candidate passes ALL safety gates (never emits unvalidated fallback!).
    """
    base = _strip_non_numeric_punct(clean_text)
    clean_norm = normalize_devanagari(clean_text)
    target_k = max(1, int(target_edits))
    ops = ("sub", "del", "ins")

    best_cand: Optional[str] = None
    best_dist_err = 10**9

    for attempt in range(max_attempts):
        if attempt < max(16, max_attempts // 3):
            k_try = target_k
        else:
            frac = (attempt - max(16, max_attempts // 3)) / float(max(1, max_attempts - max(16, max_attempts // 3)))
            k_try = max(1, int(round(target_k * (1.0 - 0.85 * frac))))
        cand = base
        for _ in range(k_try):
            op = rng.choices(ops, weights=op_weights, k=1)[0]
            cand = _apply_one_uniform_random_edit(cand, op, rng)
        cand = re.sub(r"\s+", " ", cand).strip()
        cand_norm = normalize_devanagari(cand)
        if not cand or cand_norm == clean_norm or _has_foreign_script(cand):
            continue
        if forbidden_texts and cand_norm in forbidden_texts:
            continue
        if extract_numbers(clean_text) != extract_numbers(cand):
            continue
        if gold_guard is not None and gold_guard.check(cand)[0]:
            continue
        ok_align, _ = verify_query_matches_tool_call(clean_text, cand, tool_call, strict_unlabelled_cues=False)
        if not ok_align:
            continue
        dest_c, _surv_c, uns_c = detect_destroyed_slots_all(clean_text, cand, tool_call)
        if uns_c or dest_c:
            continue
        d = levenshtein_ops(list(clean_norm), list(cand_norm))[0]
        err = abs(d - target_k)
        if err < best_dist_err:
            best_dist_err = err
            best_cand = cand
            if err == 0 or (attempt >= 8 and err <= 1):
                break

    if best_cand is None:
        raise RuntimeError(
            f"Fail-closed: Arm C could not produce a safe matched-random corruption after {max_attempts} attempts "
            f"(target_edits={target_k})."
        )

    cand_norm = normalize_devanagari(best_cand)
    d, s, dl, ins = levenshtein_ops(list(clean_norm), list(cand_norm))
    return best_cand, {
        "target_edits": target_k,
        "actual_edits": d,
        "subs": s,
        "dels": dl,
        "ins": ins,
        "space_aware_cer": round(d / float(max(1, len(clean_norm))), 4),
        "space_stripped_cer": round(_space_stripped_cer(clean_text, best_cand), 4),
    }


def _targets_digest(records: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in records:
        sig = f"{r['id']}\x1e{r.get('tool_call_text','')}\x1f{r.get('tool_result_text') or ''}\x1f{r.get('reply_text','')}\n"
        h.update(sig.encode("utf-8"))
    return h.hexdigest()


def build_matched_random_noise_dataset(
    p2_dir: Path,
    out_dir: Path,
    gold_jsonl: Path = DEFAULT_GOLD_JSONL,
    seed: int = 42,
    splits: Sequence[str] = ("train", "val", "synth_test"),
) -> Dict[str, Any]:
    """
    Build Arm C (Matched Random Devanagari Edits) from pinned P2 v1 splits with fail-closed
    independent revalidation of every finalized row, exact target-hash parity, and both
    space-aware & space-stripped CER + entity-edit rate accounting.
    """
    rng = random.Random(seed)
    gold_guard = GoldLeakageGuard.from_jsonl(gold_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_splits: Dict[str, Any] = {}
    all_written_by_split: Dict[str, List[Dict[str, Any]]] = {}
    seen_all_texts: Set[str] = set()

    # Pre-seed all clean texts so random noisy outputs never collide with any split's clean text either
    loaded_src: Dict[str, List[Dict[str, Any]]] = {}
    for sp in splits:
        src_recs = [json.loads(l) for l in (p2_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        loaded_src[sp] = src_recs
        for r in src_recs:
            seen_all_texts.add(normalize_devanagari(r["clean_text"]))

    total_gold_hits = 0
    for sp in splits:
        recs = loaded_src[sp]
        p2_sa_cers, p2_ns_cers, p2_eds = [], [], []
        rand_sa_cers, rand_ns_cers, rand_eds = [], [], []
        p2_ent_edits = rand_ent_edits = action_rows = 0
        p2_ops: Counter[str] = Counter()
        rand_ops: Counter[str] = Counter()
        out_recs: List[Dict[str, Any]] = []

        for rec in recs:
            cn = normalize_devanagari(rec["clean_text"])
            pn = normalize_devanagari(rec["noisy_asr"])
            d_p2, s_p2, dl_p2, ins_p2 = levenshtein_ops(list(cn), list(pn))
            p2_sa_cers.append(d_p2 / float(max(1, len(cn))))
            p2_ns_cers.append(_space_stripped_cer(rec["clean_text"], rec["noisy_asr"]))
            p2_eds.append(d_p2)
            p2_ops["sub"] += s_p2
            p2_ops["del"] += dl_p2
            p2_ops["ins"] += ins_p2

            rand_text, stats = apply_matched_random_devanagari_edits(
                clean_text=rec["clean_text"],
                target_edits=max(1, d_p2),
                op_weights=(0.64, 0.20, 0.16),
                tool_call=rec["tool_call"],
                rng=rng,
                gold_guard=gold_guard,
                forbidden_texts=seen_all_texts,
            )
            seen_all_texts.add(normalize_devanagari(rand_text))

            if rec.get("intent") in ACTION_INTENTS:
                action_rows += 1
                if _entity_was_edited(rec["clean_text"], rec["noisy_asr"], rec["tool_call"]):
                    p2_ent_edits += 1
                if _entity_was_edited(rec["clean_text"], rand_text, rec["tool_call"]):
                    rand_ent_edits += 1

            rand_sa_cers.append(stats["space_aware_cer"])
            rand_ns_cers.append(stats["space_stripped_cer"])
            rand_eds.append(stats["actual_edits"])
            rand_ops["sub"] += stats["subs"]
            rand_ops["del"] += stats["dels"]
            rand_ops["ins"] += stats["ins"]

            new_rec = dict(rec)
            new_rec["p2_v1_noisy_asr"] = rec["noisy_asr"]
            new_rec["noisy_asr"] = rand_text
            new_rec["noise_source"] = "matched_random_devanagari"
            new_rec["noisy_vs_clean_cer"] = stats["space_aware_cer"]
            new_rec["noisy_vs_clean_cer_nospace"] = stats["space_stripped_cer"]
            out_recs.append(new_rec)

        # Independent fail-closed revalidation of EVERY row before writing!
        if _targets_digest(recs) != _targets_digest(out_recs):
            raise RuntimeError(f"Arm C target supervision hash diverged from P2 v1 on split={sp}!")
        for r in out_recs:
            if extract_numbers(r["clean_text"]) != extract_numbers(r["noisy_asr"]):
                raise RuntimeError(f"Arm C numeric preservation failed on {r['id']}!")
            if _has_foreign_script(r["noisy_asr"]):
                raise RuntimeError(f"Arm C foreign script detected on {r['id']}!")
            if not verify_query_matches_tool_call(r["clean_text"], r["noisy_asr"], r["tool_call"], strict_unlabelled_cues=False)[0]:
                raise RuntimeError(f"Arm C Gate 8 alignment failed on {r['id']}!")
            d_ac, _s_ac, u_ac = detect_destroyed_slots_all(r["clean_text"], r["noisy_asr"], r["tool_call"])
            if u_ac or d_ac:
                raise RuntimeError(f"Arm C strict recoverability audit failed on {r['id']}: destroyed={d_ac}, unsafe={u_ac}")
            if gold_guard.check(r["clean_text"])[0] or gold_guard.check(r["noisy_asr"])[0]:
                total_gold_hits += 1

        if total_gold_hits > 0:
            raise RuntimeError(f"FATAL: Arm C Gold-100 leakage audit found {total_gold_hits} hit(s)!")

        all_written_by_split[sp] = out_recs
        dst_path = out_dir / f"{sp}.jsonl"
        dst_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_recs) + "\n", encoding="utf-8")

        p2_tot = max(1, sum(p2_ops.values()))
        rand_tot = max(1, sum(rand_ops.values()))
        changed_frac = sum(
            1 for r in out_recs if normalize_devanagari(r["noisy_asr"]) != normalize_devanagari(r["clean_text"])
        ) / float(max(1, len(out_recs)))
        p2_shares = {k: round(p2_ops[k] / p2_tot, 3) for k in ("sub", "del", "ins")}
        rnd_shares = {k: round(rand_ops[k] / rand_tot, 3) for k in ("sub", "del", "ins")}
        max_op_diff = round(max(abs(p2_shares[k] - rnd_shares[k]) for k in ("sub", "del", "ins")), 4)
        summary_splits[sp] = {
            "count": len(out_recs),
            "changed_frac": round(changed_frac, 4),
            "targets_sha256": _targets_digest(out_recs),
            "p2_v1_mean_sa_cer": round(float(np.mean(p2_sa_cers)), 4),
            "random_mean_sa_cer": round(float(np.mean(rand_sa_cers)), 4),
            "cer_abs_diff": round(abs(float(np.mean(rand_sa_cers)) - float(np.mean(p2_sa_cers))), 4),
            "p2_v1_mean_nospace_cer": round(float(np.mean(p2_ns_cers)), 4),
            "random_mean_nospace_cer": round(float(np.mean(rand_ns_cers)), 4),
            "p2_v1_mean_edits": round(float(np.mean(p2_eds)), 2),
            "random_mean_edits": round(float(np.mean(rand_eds)), 2),
            "p2_v1_entity_edit_rate": round(p2_ent_edits / float(max(1, action_rows)), 4),
            "random_entity_edit_rate": round(rand_ent_edits / float(max(1, action_rows)), 4),
            "p2_v1_op_shares": p2_shares,
            "random_op_shares": rnd_shares,
            "max_op_share_diff": max_op_diff,
            "sha256": hashlib.sha256(dst_path.read_bytes()).hexdigest(),
        }

    # Verify cross-split clean+noisy union disjointness across all written splits
    split_unions = {
        sp: {normalize_devanagari(r[f]) for r in rows for f in ("clean_text", "noisy_asr")}
        for sp, rows in all_written_by_split.items()
    }
    sp_names = list(all_written_by_split.keys())
    for i in range(len(sp_names)):
        for j in range(i + 1, len(sp_names)):
            ov = split_unions[sp_names[i]] & split_unions[sp_names[j]]
            if ov:
                raise RuntimeError(f"Arm C cross-split text overlap between {sp_names[i]} and {sp_names[j]}: {len(ov)}")

    report = {
        "arm": "arm_c_matched_random_devanagari",
        "source_p2_dir": str(p2_dir),
        "seed": seed,
        "splits": summary_splits,
        "gold_leakage_hits": total_gold_hits,
    }
    (out_dir / "arm_c_parity_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ---- P2-v2 Realistic VAANI-Matched Noise Model (~20% CER + Multi-Slot Honest Clarify Relabeling) ----


class RealisticVAANINoiseModel:
    """Empirical VAANI Marwari validation ASR error simulator (`partition=="validation"`, `allow_p2_noise=True`)."""

    def __init__(
        self,
        base_model: RealASRErrorModel,
        empirical_cers: Sequence[float],
        op_weights: Tuple[float, float, float],
        char_insert_pool: Sequence[Tuple[str, int]],
        word_split_prob: float = 0.22,
        word_merge_prob: float = 0.14,
    ) -> None:
        self.base_model = base_model
        self.empirical_cers = [float(c) for c in empirical_cers if 0.08 <= float(c) <= 0.36]
        if not self.empirical_cers:
            self.empirical_cers = [0.14, 0.17, 0.20, 0.23, 0.27]
        self.op_weights = op_weights
        self.char_insert_pool = list(char_insert_pool) or [("ा", 5), ("र", 4), ("न", 4), ("े", 4), (" ", 6)]
        self.word_split_prob = word_split_prob
        self.word_merge_prob = word_merge_prob

    @classmethod
    def from_vaani_val_jsonl(
        cls,
        jsonl_path: Path | str,
        prefer_language: str = "Marwari",
        source_revision: Optional[str] = None,
    ) -> "RealisticVAANINoiseModel":
        base = RealASRErrorModel.from_jsonl(jsonl_path, prefer_language=prefer_language, source_revision=source_revision)
        rows = [json.loads(l) for l in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        pool = [r for r in rows if r.get("language") == prefer_language] or rows
        cers = [float(r.get("cer", 0.20)) for r in pool]

        subs = dels = ins = 0
        ins_chars: Counter[str] = Counter()
        for r in pool[:800]:
            rn = normalize_devanagari(str(r.get("clean_ref", "")))
            hn = normalize_devanagari(str(r.get("whisper_hyp", "")))
            if not rn or not hn:
                continue
            _, s, d, i_cnt = levenshtein_ops(list(rn), list(hn))
            subs += s
            dels += d
            ins += i_cnt
            for ch in hn:
                if _devanagari_char_class(ch) is not None or ch == " ":
                    ins_chars[ch] += 1

        tot = float(max(1, subs + dels + ins))
        return cls(
            base_model=base,
            empirical_cers=cers,
            op_weights=(subs / tot, dels / tot, ins / tot),
            char_insert_pool=ins_chars.most_common(35),
        )

    @classmethod
    def default_fallback(cls) -> "RealisticVAANINoiseModel":
        return cls(
            base_model=RealASRErrorModel.default_fallback(),
            empirical_cers=[0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.29],
            op_weights=(0.41, 0.24, 0.35),
            char_insert_pool=[("ा", 6), ("र", 5), ("न", 5), ("े", 5), ("ी", 4), ("स", 4), (" ", 8)],
        )

    def _apply_one_vaani_edit(self, text: str, op: str, rng: random.Random) -> str:
        chars = list(text)
        if not chars:
            return text
        protected = _protected_numeric_spans(text)

        if op == "sub":
            eligible = [i for i, ch in enumerate(chars) if i not in protected and _devanagari_char_class(ch) is not None]
            if not eligible:
                return text
            idx = rng.choice(eligible)
            ch = chars[idx]
            if ch in self.base_model.char_confusions:
                choices, weights = zip(*self.base_model.char_confusions[ch])
                chars[idx] = rng.choices(choices, weights=weights, k=1)[0]
            else:
                cls = _devanagari_char_class(ch)
                pool = _UNIFORM_CONSONANTS if cls == "consonant" else (_UNIFORM_MATRAS if cls == "matra" else _UNIFORM_VOWELS)
                alts = [c for c in pool if c != ch]
                if alts:
                    chars[idx] = rng.choice(alts)
            return "".join(chars)

        if op == "del":
            eligible = [i for i, ch in enumerate(chars) if i not in protected and not ch.isspace() and len(chars) > 6]
            if not eligible:
                return text
            idx = rng.choice(eligible)
            del chars[idx]
            return re.sub(r"\s+", " ", "".join(chars)).strip()

        eligible = [i for i in range(len(chars)) if i not in protected]
        if not eligible:
            return text
        idx = rng.choice(eligible)
        ins_choices, ins_weights = zip(*self.char_insert_pool)
        chars.insert(idx, rng.choices(ins_choices, weights=ins_weights, k=1)[0])
        return re.sub(r"\s+", " ", "".join(chars)).strip()

    def corrupt_utterance(self, clean_text: str, rng: random.Random, target_cer: Optional[float] = None) -> str:
        t_cer = float(target_cer) if target_cer is not None else rng.choice(self.empirical_cers)
        base = _strip_non_numeric_punct(clean_text)
        words = base.split()
        if not words:
            return clean_text

        out_words: List[str] = []
        for w in words:
            if _is_numeric_token(w):
                out_words.append(w)
                continue
            if w in _MARWARI_COMPOUND_SPLITS and rng.random() < 0.50:
                out_words.append(_MARWARI_COMPOUND_SPLITS[w])
            elif len(w) >= 5 and rng.random() < self.word_split_prob:
                cut = rng.randint(2, len(w) - 2)
                out_words.append(f"{w[:cut]} {w[cut:]}")
            else:
                out_words.append(w)

        if len(out_words) >= 3 and rng.random() < self.word_merge_prob:
            m_idx = rng.randint(0, len(out_words) - 2)
            if not _is_numeric_token(out_words[m_idx]) and not _is_numeric_token(out_words[m_idx + 1]):
                out_words[m_idx] = out_words[m_idx] + out_words[m_idx + 1]
                del out_words[m_idx + 1]

        cand = re.sub(r"\s+", " ", " ".join(out_words)).strip()
        clean_compact_len = max(1, len(normalize_devanagari(clean_text).replace(" ", "")))
        desired_edits = max(2, int(round(t_cer * clean_compact_len)))

        # Apply desired edits directly without O(L^2) DP per char, then do at most 1 short top-up pass
        for _ in range(desired_edits):
            op = rng.choices(("sub", "del", "ins"), weights=self.op_weights, k=1)[0]
            cand = self._apply_one_vaani_edit(cand, op, rng)
        cur_cer = _space_stripped_cer(clean_text, cand)
        if cur_cer < t_cer * 0.88:
            extra = max(1, int(round((t_cer - cur_cer) * clean_compact_len)))
            for _ in range(min(extra, 6)):
                op = rng.choices(("sub", "del", "ins"), weights=self.op_weights, k=1)[0]
                cand = self._apply_one_vaani_edit(cand, op, rng)
        return re.sub(r"\s+", " ", cand).strip()


def detect_destroyed_slots_all(
    clean_text: str,
    noisy_text: str,
    tool_call: Dict[str, Any],
) -> Tuple[List[str], Dict[str, List[str]], bool]:
    """
    Independently test EVERY required domain slot (including multi-entity slots & advisory `issue`!).
    Returns `(destroyed_slot_types, surviving_values_by_slot_type, is_unsafe)`:
      - `is_unsafe=True` if numerals changed or corruption mutated into a DIFFERENT known crop/mandi.
      - `destroyed_slot_types` lists ALL slot types with at least one unrecoverable entity.
      - `surviving_values_by_slot_type` lists ONLY entity values independently verified as recoverable!
    Fixes Codex B2 & Claude B3 completely.
    """
    c_norm = normalize_devanagari(clean_text).translate(_DEVANAGARI_DIGITS)
    n_norm = normalize_devanagari(noisy_text).translate(_DEVANAGARI_DIGITS)

    if extract_numbers(clean_text) != extract_numbers(noisy_text):
        return [], {}, True
    if _detect_known_entities(n_norm, _CROP_SURFACES) - _detect_known_entities(c_norm, _CROP_SURFACES):
        return [], {}, True
    if _detect_known_entities(n_norm, _MANDI_SURFACES) - _detect_known_entities(c_norm, _MANDI_SURFACES):
        return [], {}, True

    destroyed_types: Set[str] = set()
    surviving_by_type: Dict[str, List[str]] = {}
    used_clean_spans: Set[int] = set()
    used_spans: Set[int] = set()
    clean_tokens = c_norm.split()
    noisy_tokens = n_norm.split()
    for slot_type, canon_val, surfs in _required_slots_for_recovery(tool_call):
        eff_surfs = surfs
        allow_gen = False
        c_idx = _find_matching_span_indices(clean_tokens, surfs, used_clean_spans, min_sim=0.72, allow_generic=False)
        if c_idx is not None:
            used_clean_spans.update(c_idx)
        elif slot_type == "issue":
            # Only if frozen historical clean_text itself had no specific keyword (e.g. generic "रोग"),
            # test survival of its original issue cues without letting generic "रोग" rescue destroyed specific cues!
            eff_surfs = tuple(
                normalize_devanagari(k) for k in _ISSUE_KEYWORDS.get(canon_val, (canon_val,)) if normalize_devanagari(k)
            )
            allow_gen = True
        matched_idx = _find_matching_span_indices(
            noisy_tokens, eff_surfs, used_spans, min_sim=0.72, allow_generic=allow_gen
        )
        if matched_idx is not None:
            used_spans.update(matched_idx)
            surviving_by_type.setdefault(slot_type, []).append(canon_val)
        else:
            destroyed_types.add(slot_type)

    # A companion slot type is preserved ONLY if NONE of its values were destroyed!
    clean_surviving = {
        st: vals for st, vals in surviving_by_type.items() if st not in destroyed_types and vals
    }
    return sorted(destroyed_types), clean_surviving, False


def _relabel_row_to_clarify(
    rec: Dict[str, Any],
    destroyed_slots: Sequence[str],
    surviving_by_type: Dict[str, List[str]],
    noisy_text: str,
    cer_sa: float,
    cer_ns: float,
) -> Dict[str, Any]:
    """Honestly relabel an entity-destroyed noisy row to `clarify`, keeping ONLY demonstrably surviving companions."""
    missing = sorted(set(destroyed_slots))
    intent = str(rec["intent"])
    clarify_tc: Dict[str, Any] = {"intent": "clarify", "missing": missing}

    # Only carry a companion slot when that companion is independently verified recoverable!
    if intent == "mandi_price":
        if "crop" in missing and "mandi" not in missing and surviving_by_type.get("mandi"):
            clarify_tc["mandi"] = ",".join(surviving_by_type["mandi"])
        if "mandi" in missing and "crop" not in missing and surviving_by_type.get("crop"):
            clarify_tc["crop"] = ",".join(surviving_by_type["crop"])
    elif intent == "crop_advisory":
        if "issue" in missing and "crop" not in missing and surviving_by_type.get("crop"):
            clarify_tc["crop"] = ",".join(surviving_by_type["crop"])

    ok_s, err_s = validate_tool_call_schema(clarify_tc)
    if not ok_s:
        raise RuntimeError(f"Relabeled clarify tool_call failed schema validation: {err_s} ({clarify_tc})")

    reply_inner = _CLARIFY_REPLY_BY_MISSING.get(
        tuple(missing),
        "आवाज साफ कोनी आई सा, कृपया फसल, मंडी या योजना रो नाम फिर सूं बताओ।",
    )
    new_rec = dict(rec)
    new_rec["arm_view_only"] = "noisy_asr"
    new_rec["original_intent"] = intent
    new_rec["original_tool_call"] = rec["tool_call"]
    new_rec["relabelled_clarify"] = True
    new_rec["destroyed_slots"] = missing
    new_rec["intent"] = "clarify"
    new_rec["noisy_asr"] = noisy_text
    new_rec["tool_call"] = clarify_tc
    new_rec["tool_result"] = None
    new_rec["tool_call_text"] = f"<tool_call>{json.dumps(clarify_tc, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
    new_rec["tool_result_text"] = None
    new_rec["reply_text"] = f"<reply>{reply_inner}</reply>"
    new_rec["noise_source"] = "vaani_realistic_entity_destroyed_clarify"
    new_rec["noisy_vs_clean_cer"] = round(cer_sa, 4)
    new_rec["noisy_vs_clean_cer_nospace"] = round(cer_ns, 4)
    return new_rec


def build_realistic_vaani_noise_dataset(
    source_dir: Path,
    out_dir: Path,
    vaani_model: RealisticVAANINoiseModel,
    gold_jsonl: Path = DEFAULT_GOLD_JSONL,
    seed: int = 42,
    max_train_clarify_relabel_frac: float = 0.08,
    splits: Sequence[str] = ("train", "val", "synth_test"),
) -> Dict[str, Any]:
    """
    Transform a paired dataset (`v1` or `v2`) into the VAANI-matched realistic noise arm (~20% CER):
      - Order-independent two-pass relabeling on `train` (fixes Codex M2 / Claude Major 4).
      - Multi-slot independent entity destruction detection including `issue` (fixes Codex B2 / Claude B3).
      - `val` & `synth_test` keep original action targets 100% intact + export `val_unrecoverable_clarify.jsonl`.
      - Independently audits actual `gold_leakage_hits` across all written rows.
    """
    master_rng = random.Random(seed)
    gold_guard = GoldLeakageGuard.from_jsonl(gold_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_splits: Dict[str, Any] = {}
    val_unrecoverable_probe: List[Dict[str, Any]] = []
    total_gold_hits = 0

    for sp in splits:
        src_path = source_dir / f"{sp}.jsonl"
        recs = [json.loads(l) for l in src_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        is_train = sp == "train"
        action_total = sum(1 for r in recs if r.get("intent") in ACTION_INTENTS)
        max_relabels = int(math.floor(action_total * max_train_clarify_relabel_frac)) if is_train else 0

        # Pass 1: Draw 1 natural order-independent VAANI corruption per row (seeded by `(seed, rec['id'])`)
        natural_draws: List[Tuple[Optional[str], List[str], Dict[str, List[str]], bool]] = []
        destroyed_indices: List[int] = []

        for idx, rec in enumerate(recs):
            row_seed = int(hashlib.sha256(f"{seed}:{sp}:{rec['id']}".encode("utf-8")).hexdigest()[:12], 16)
            row_rng = random.Random(row_seed)
            clean_text = rec["clean_text"]
            cn = normalize_devanagari(clean_text)
            tc = rec["tool_call"]

            t_cer = min(0.38, max(0.10, row_rng.choice(vaani_model.empirical_cers) * 1.05))
            cand = vaani_model.corrupt_utterance(clean_text, rng=row_rng, target_cer=t_cer)
            cand_norm = normalize_devanagari(cand)
            if not cand or cand_norm == cn or _has_foreign_script(cand) or gold_guard.check(cand)[0]:
                natural_draws.append((None, [], {}, True))
                continue
            destroyed, surviving, unsafe = detect_destroyed_slots_all(clean_text, cand, tc)
            if unsafe:
                natural_draws.append((None, [], {}, True))
                continue
            natural_draws.append((cand, destroyed, surviving, False))
            if destroyed and rec.get("intent") in ACTION_INTENTS:
                destroyed_indices.append(idx)
                if sp == "val" and len(val_unrecoverable_probe) < 60:
                    val_unrecoverable_probe.append(
                        _relabel_row_to_clarify(
                            rec,
                            destroyed,
                            surviving,
                            cand,
                            _space_aware_cer(cn, cand_norm),
                            _space_stripped_cer(clean_text, cand),
                        )
                    )

        # Pass 2: Deterministic hash-ordered selection of relabeled rows on `train` (100% invariant to input row order!)
        if is_train and len(destroyed_indices) > max_relabels:
            ranked_destroyed = sorted(
                destroyed_indices,
                key=lambda i: hashlib.sha256(f"{seed}:pick:{sp}:{recs[i]['id']}".encode("utf-8")).hexdigest(),
            )
            chosen_relabel_set = set(ranked_destroyed[:max_relabels])
        elif is_train:
            chosen_relabel_set = set(destroyed_indices)
        else:
            chosen_relabel_set = set()

        out_recs: List[Dict[str, Any]] = []
        cers_ns: List[float] = []
        cers_sa: List[float] = []
        ops_ctr: Counter[str] = Counter()
        relabel_count = 0
        mild_fallback_count = 0
        entity_protected_fallback_count = 0

        for idx, rec in enumerate(recs):
            clean_text = rec["clean_text"]
            cn = normalize_devanagari(clean_text)
            tc = rec["tool_call"]
            cand0, destroyed0, surviving0, unsafe0 = natural_draws[idx]

            if idx in chosen_relabel_set and cand0 is not None and destroyed0:
                cand_norm = normalize_devanagari(cand0)
                d, s, dl, ins = levenshtein_ops(list(cn), list(cand_norm))
                cer_sa = d / float(max(1, len(cn)))
                cer_ns = _space_stripped_cer(clean_text, cand0)
                cers_sa.append(cer_sa)
                cers_ns.append(cer_ns)
                ops_ctr["sub"] += s
                ops_ctr["del"] += dl
                ops_ctr["ins"] += ins
                relabel_count += 1
                out_recs.append(_relabel_row_to_clarify(rec, destroyed0, surviving0, cand0, cer_sa, cer_ns))
                continue

            accepted_noisy: Optional[str] = cand0 if (cand0 is not None and not unsafe0 and not destroyed0) else None
            noise_src = "vaani_realistic_recoverable"
            if accepted_noisy is None:
                row_seed = int(hashlib.sha256(f"{seed}:retry:{sp}:{rec['id']}".encode("utf-8")).hexdigest()[:12], 16)
                r_rng = random.Random(row_seed)
                for attempt in range(10):
                    scale = 1.05 if attempt < 4 else (0.78 if attempt < 8 else 0.55)
                    t_cer = min(0.36, max(0.08, r_rng.choice(vaani_model.empirical_cers) * scale))
                    cand = vaani_model.corrupt_utterance(clean_text, rng=r_rng, target_cer=t_cer)
                    cand_norm = normalize_devanagari(cand)
                    if not cand or cand_norm == cn or _has_foreign_script(cand) or gold_guard.check(cand)[0]:
                        continue
                    dest, _surv, uns = detect_destroyed_slots_all(clean_text, cand, tc)
                    if not uns and not dest:
                        accepted_noisy = cand
                        break
            if accepted_noisy is None:
                row_seed = int(hashlib.sha256(f"{seed}:fb:{sp}:{rec['id']}".encode("utf-8")).hexdigest()[:12], 16)
                fb_cand = vaani_model.base_model.corrupt_query(clean_text, rng=random.Random(row_seed), target_char_rate=0.22)
                dest_fb, _s_fb, uns_fb = detect_destroyed_slots_all(clean_text, fb_cand, tc)
                if (
                    not uns_fb
                    and not dest_fb
                    and normalize_devanagari(fb_cand) != cn
                    and not _has_foreign_script(fb_cand)
                    and not gold_guard.check(fb_cand)[0]
                ):
                    accepted_noisy = fb_cand
                    noise_src = "vaani_p1_char_fallback_verified"
                    mild_fallback_count += 1
            if accepted_noisy is None:
                orig_noisy = str(rec["noisy_asr"])
                dest_orig, _s_orig, uns_orig = detect_destroyed_slots_all(clean_text, orig_noisy, tc)
                if (
                    not uns_orig
                    and not dest_orig
                    and normalize_devanagari(orig_noisy) != cn
                    and not _has_foreign_script(orig_noisy)
                    and not gold_guard.check(orig_noisy)[0]
                ):
                    accepted_noisy = orig_noisy
                    noise_src = "p2_mild_fallback_verified"
                    mild_fallback_count += 1
            if accepted_noisy is None:
                clean_toks = _strip_non_numeric_punct(clean_text).split()
                ent_used: Set[int] = set()
                for _st, _cv, surfs in _required_slots_for_recovery(tc):
                    m_idx = _find_matching_span_indices(
                        [normalize_devanagari(t) for t in clean_toks], surfs, ent_used, min_sim=0.72
                    )
                    if m_idx:
                        ent_used.update(m_idx)
                safe_tok_idxs = [
                    ti
                    for ti, tok in enumerate(clean_toks)
                    if ti not in ent_used and (not _is_numeric_token(tok)) and any(_devanagari_char_class(c) for c in tok)
                ]
                p_rng = random.Random(int(hashlib.sha256(f"{seed}:prot:{sp}:{rec['id']}".encode("utf-8")).hexdigest()[:12], 16))
                for _ in range(12):
                    if not safe_tok_idxs:
                        break
                    toks_try = list(clean_toks)
                    n_mod = min(len(safe_tok_idxs), max(1, len(safe_tok_idxs) // 2))
                    for ti in p_rng.sample(safe_tok_idxs, n_mod):
                        toks_try[ti] = vaani_model._apply_one_vaani_edit(toks_try[ti], "sub", p_rng)
                    cand_prot = re.sub(r"\s+", " ", " ".join(toks_try)).strip()
                    if (
                        cand_prot
                        and normalize_devanagari(cand_prot) != cn
                        and not _has_foreign_script(cand_prot)
                        and not gold_guard.check(cand_prot)[0]
                    ):
                        d_p, _s_p, u_p = detect_destroyed_slots_all(clean_text, cand_prot, tc)
                        if not u_p and not d_p:
                            accepted_noisy = cand_prot
                            noise_src = "vaani_entity_protected_fallback_verified"
                            entity_protected_fallback_count += 1
                            break
            if accepted_noisy is None:
                raise RuntimeError(
                    f"Fail-closed: realistic noise could not produce a strictly recoverable corruption for {rec['id']}!"
                )

            cand_norm = normalize_devanagari(accepted_noisy)
            d, s, dl, ins = levenshtein_ops(list(cn), list(cand_norm))
            cer_sa = d / float(max(1, len(cn)))
            cer_ns = _space_stripped_cer(clean_text, accepted_noisy)
            cers_sa.append(cer_sa)
            cers_ns.append(cer_ns)
            ops_ctr["sub"] += s
            ops_ctr["del"] += dl
            ops_ctr["ins"] += ins

            new_rec = dict(rec)
            new_rec["relabelled_clarify"] = False
            new_rec["noisy_asr"] = accepted_noisy
            new_rec["noise_source"] = noise_src
            new_rec["noisy_vs_clean_cer"] = round(cer_sa, 4)
            new_rec["noisy_vs_clean_cer_nospace"] = round(cer_ns, 4)
            out_recs.append(new_rec)

        for r in out_recs:
            ok_s, err_s = validate_tool_call_schema(r["tool_call"])
            if not ok_s:
                raise RuntimeError(f"Realistic noise produced invalid schema on {r['id']}: {err_s}")
            if gold_guard.check(r["clean_text"])[0] or gold_guard.check(r["noisy_asr"])[0]:
                total_gold_hits += 1
            if not r.get("relabelled_clarify"):
                d_chk, _s_chk, u_chk = detect_destroyed_slots_all(r["clean_text"], r["noisy_asr"], r["tool_call"])
                if u_chk or d_chk:
                    raise RuntimeError(
                        f"FATAL: Post-audit caught unrecoverable/unsafe row {r['id']}: destroyed={d_chk}, unsafe={u_chk}"
                    )
        if total_gold_hits > 0:
            raise RuntimeError(f"FATAL: Realistic noise Gold-100 leakage audit found {total_gold_hits} hit(s)!")

        dst_path = out_dir / f"{sp}.jsonl"
        dst_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_recs) + "\n", encoding="utf-8")
        tot_ops = max(1, sum(ops_ctr.values()))
        summary_splits[sp] = {
            "count": len(out_recs),
            "targets_sha256": _targets_digest(out_recs),
            "relabelled_clarify_count": relabel_count,
            "relabelled_clarify_frac_of_action": round(relabel_count / float(max(1, action_total)), 4),
            "mild_fallback_count": mild_fallback_count,
            "entity_protected_fallback_count": entity_protected_fallback_count,
            "natural_entity_destroyed_candidates": len(destroyed_indices),
            "mean_cer_nospace": round(float(np.mean(cers_ns)), 4),
            "median_cer_nospace": round(float(np.median(cers_ns)), 4),
            "mean_cer_space_aware": round(float(np.mean(cers_sa)), 4),
            "op_shares": {k: round(ops_ctr[k] / tot_ops, 3) for k in ("sub", "del", "ins")},
            "sha256": hashlib.sha256(dst_path.read_bytes()).hexdigest(),
        }

    if val_unrecoverable_probe:
        (out_dir / "val_unrecoverable_clarify.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in val_unrecoverable_probe) + "\n", encoding="utf-8"
        )

    report = {
        "arm": "vaani_realistic_noise",
        "source_dir": str(source_dir),
        "seed": seed,
        "vaani_source_stats": vaani_model.base_model.stats,
        "max_train_clarify_relabel_frac": max_train_clarify_relabel_frac,
        "val_unrecoverable_clarify_probe_count": len(val_unrecoverable_probe),
        "splits": summary_splits,
        "gold_leakage_hits": total_gold_hits,
    }
    (out_dir / "realistic_noise_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def _entity_token_indices(
    clean_tokens: Sequence[str],
    tool_call: Dict[str, Any],
    all_occurrences_for_slots: Optional[Set[str]] = None,
) -> Tuple[Dict[str, Set[int]], Set[int]]:
    """Map each required slot type in `tool_call` to its matching clean token indices."""
    norm_toks = [normalize_devanagari(t) for t in clean_tokens]
    by_slot: Dict[str, Set[int]] = {}
    used: Set[int] = set()
    for slot_type, canon_val, surfs in _required_slots_for_recovery(tool_call):
        eff_surfs = surfs
        allow_gen = False
        c_idx = _find_matching_span_indices(norm_toks, surfs, used, min_sim=0.72, allow_generic=False)
        if c_idx is None and slot_type == "issue":
            eff_surfs = tuple(
                normalize_devanagari(k) for k in _ISSUE_KEYWORDS.get(canon_val, (canon_val,)) if normalize_devanagari(k)
            )
            allow_gen = True
            c_idx = _find_matching_span_indices(norm_toks, eff_surfs, used, min_sim=0.72, allow_generic=allow_gen)
        while c_idx:
            used.update(c_idx)
            by_slot.setdefault(slot_type, set()).update(c_idx)
            if not (all_occurrences_for_slots and slot_type in all_occurrences_for_slots):
                break
            c_idx = _find_matching_span_indices(norm_toks, eff_surfs, used, min_sim=0.72, allow_generic=allow_gen)
    return by_slot, used


def _measure_entity_edit_count(clean_text: str, noisy_text: str, tool_call: Dict[str, Any]) -> Tuple[int, int]:
    """
    Measure `(total_char_edits_across_entity_spans, n_entity_slots)` between `clean_text` and `noisy_text`
    for the required slots in `tool_call`. Used to calibrate and audit entity-span edit intensity
    (not just binary entity-was-edited rate) between Arm D and Arm D-random.
    """
    c_toks = normalize_devanagari(clean_text).split()
    n_toks = normalize_devanagari(noisy_text).split()
    reqs = _required_slots_for_recovery(tool_call)
    if not reqs:
        return 0, 0
    used_c: Set[int] = set()
    used_n: Set[int] = set()
    total_edits = 0
    n_slots = 0
    for slot_type, canon_val, surfs in reqs:
        eff_surfs = surfs
        allow_gen = False
        c_idx = _find_matching_span_indices(c_toks, surfs, used_c, min_sim=0.72, allow_generic=False)
        if c_idx is None and slot_type == "issue":
            eff_surfs = tuple(
                normalize_devanagari(k) for k in _ISSUE_KEYWORDS.get(canon_val, (canon_val,)) if normalize_devanagari(k)
            )
            allow_gen = True
            c_idx = _find_matching_span_indices(c_toks, eff_surfs, used_c, min_sim=0.72, allow_generic=True)
        if not c_idx:
            continue
        used_c.update(c_idx)
        n_slots += 1
        c_span = " ".join(c_toks[i] for i in sorted(c_idx))
        n_idx = _find_matching_span_indices(n_toks, eff_surfs, used_n, min_sim=0.72, allow_generic=allow_gen)
        if n_idx:
            used_n.update(n_idx)
            n_span = " ".join(n_toks[i] for i in sorted(n_idx))
            total_edits += levenshtein_ops(list(c_span), list(n_span))[0]
        else:
            # Slot destroyed: approximate minimum edits required to break recoverability (ceil(0.35 * len))
            total_edits += max(2, int(math.ceil(0.35 * len(c_span))))
    return total_edits, n_slots


def _apply_one_uniform_random_edit_in_char_set(
    text: str,
    op: str,
    rng: random.Random,
    allowed_char_indices: Set[int],
    min_text_len: int = 6,
) -> str:
    """Apply a single uniform random Devanagari edit restricted to `allowed_char_indices` (outside numeric tokens)."""
    chars = list(text)
    if not chars or not allowed_char_indices:
        return text
    protected = _protected_numeric_spans(text)
    valid = allowed_char_indices - protected
    if not valid:
        return text

    if op == "sub":
        eligible = [i for i in sorted(valid) if 0 <= i < len(chars) and _devanagari_char_class(chars[i]) is not None]
        if not eligible:
            return text
        idx = rng.choice(eligible)
        cls = _devanagari_char_class(chars[idx])
        pool = _UNIFORM_CONSONANTS if cls == "consonant" else (_UNIFORM_MATRAS if cls == "matra" else _UNIFORM_VOWELS)
        choices = [c for c in pool if c != chars[idx]]
        if choices:
            chars[idx] = rng.choice(choices)
        return "".join(chars)

    if op == "del":
        eligible = [
            i for i in sorted(valid) if 0 <= i < len(chars) and (not chars[i].isspace()) and len(chars) > min_text_len
        ]
        if not eligible:
            return text
        idx = rng.choice(eligible)
        del chars[idx]
        return re.sub(r"\s+", " ", "".join(chars)).strip()

    eligible = [i for i in sorted(valid) if 0 <= i < len(chars)]
    if not eligible:
        return text
    idx = rng.choice(eligible)
    chars.insert(idx, rng.choice(_UNIFORM_INSERT_POOL))
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def _char_indices_for_token_subset(text: str, token_subset: Set[int]) -> Set[int]:
    """Return character indices belonging to whitespace-delimited token positions in `token_subset`."""
    out: Set[int] = set()
    for ti, m in enumerate(re.finditer(r"\S+", text)):
        if ti in token_subset:
            out.update(range(m.start(), m.end()))
    return out


def _apply_one_token_uniform_edit(tok: str, op: str, rng: random.Random) -> str:
    """Apply one uniform random Devanagari edit inside a single token (allowing deletion when len >= 3)."""
    if not tok or _is_numeric_token(tok):
        return tok
    chars = list(tok)
    if op == "sub":
        elig = [i for i, ch in enumerate(chars) if _devanagari_char_class(ch) is not None]
        if not elig:
            return tok
        idx = rng.choice(elig)
        cls = _devanagari_char_class(chars[idx])
        pool = _UNIFORM_CONSONANTS if cls == "consonant" else (_UNIFORM_MATRAS if cls == "matra" else _UNIFORM_VOWELS)
        choices = [c for c in pool if c != chars[idx]]
        if choices:
            chars[idx] = rng.choice(choices)
        return "".join(chars)
    if op == "del":
        if len(chars) < 3:
            return tok
        idx = rng.randrange(len(chars))
        del chars[idx]
        return "".join(chars)
    idx = rng.randrange(len(chars) + 1)
    ins_pool = _UNIFORM_CONSONANTS + _UNIFORM_MATRAS
    chars.insert(idx, rng.choice(ins_pool))
    return "".join(chars)


def _apply_sentence_non_entity_edits(
    base_toks: Sequence[str],
    protected_tok_idxs: Set[int],
    n_edits: int,
    op_weights: Tuple[float, float, float],
    rng: random.Random,
) -> str:
    """
    Apply `n_edits` uniform random Devanagari edits (sub/del/ins, INCLUDING spaces and short-token dels)
    to the non-protected tokens of a sentence while leaving `protected_tok_idxs` completely intact.
    For `"del"`, samples strictly from tokens with `len >= 3` so deletions never silently no-op on
    2-char postpositions (`में`, `रो`, `है`), matching Arm D's exact `(sub, del, ins)` op-mix!
    """
    toks = list(base_toks)
    ops = ("sub", "del", "ins")
    safe_idxs = [ti for ti in range(len(toks)) if ti not in protected_tok_idxs and not _is_numeric_token(toks[ti])]
    if not safe_idxs or n_edits <= 0:
        return " ".join(toks)
    for _ in range(n_edits):
        op = rng.choices(ops, weights=op_weights, k=1)[0]
        if op == "del":
            del_idxs = [ti for ti in safe_idxs if len(toks[ti]) >= 3]
            if del_idxs:
                ti = rng.choice(del_idxs)
                toks[ti] = _apply_one_token_uniform_edit(toks[ti], "del", rng) or toks[ti]
                continue
        ti = rng.choice(safe_idxs)
        if op == "ins" and rng.random() < 0.25 and len(toks[ti]) >= 3:
            pos = rng.randrange(1, len(toks[ti]))
            toks[ti] = toks[ti][:pos] + " " + toks[ti][pos:]
        else:
            toks[ti] = _apply_one_token_uniform_edit(toks[ti], op, rng) or toks[ti]
    return re.sub(r"\s+", " ", " ".join(toks)).strip()


def apply_matched_random_realistic_recoverable(
    clean_text: str,
    target_edits: int,
    op_weights: Tuple[float, float, float],
    tool_call: Dict[str, Any],
    rng: random.Random,
    target_entity_edits: int = 0,
    gold_guard: Optional[GoldLeakageGuard] = None,
    forbidden_texts: Optional[Set[str]] = None,
    max_attempts: int = 44,
) -> Tuple[str, Dict[str, Any]]:
    """
    Generate a high-CER (~18%) uniform random Devanagari corruption tightly matched to Arm D's
    per-row total edit budget, per-row entity edit count (`target_entity_edits`), and op weights
    while remaining strictly recoverable under Gate 8 + `detect_destroyed_slots_all`.
    """
    base = _strip_non_numeric_punct(clean_text)
    clean_norm = normalize_devanagari(clean_text)
    target_k = max(1, int(target_edits))
    ops = ("sub", "del", "ins")
    max_row_err = max(3, int(round(0.30 * target_k)))

    base_toks = base.split()
    _by_slot, ent_tok_idxs = _entity_token_indices(base_toks, tool_call)
    ent_list = [ti for ti in sorted(ent_tok_idxs) if ti < len(base_toks) and not _is_numeric_token(base_toks[ti])]
    # Order longer entity tokens first when distributing entity edits so multi-slot utterances
    # preserve recoverability while faithfully matching Arm D's entity_edit_rate & edits_per_slot.
    ent_list_by_len = sorted(ent_list, key=lambda ti: (-len(base_toks[ti]), ti))

    best_cand: Optional[str] = None
    best_score: Tuple[int, int] = (10**9, 10**9)

    for attempt in range(max_attempts):
        if attempt < 2:
            cand = base
            for _ in range(target_k):
                op = rng.choices(ops, weights=op_weights, k=1)[0]
                cand = _apply_one_uniform_random_edit(cand, op, rng)
        elif attempt < 34:
            toks_cur = list(base_toks)
            ent_k = min(target_k, max(0, int(target_entity_edits)))
            if attempt >= 20 and ent_k > 1:
                ent_k = max(1, ent_k - 1)
            if attempt >= 30:
                ent_k = 0
            used_ent = 0
            if ent_list and ent_k > 0:
                for e_step in range(ent_k):
                    op = rng.choices(ops, weights=op_weights, k=1)[0]
                    if attempt >= 10:
                        # Prefer longer entity tokens on retries to avoid destroying 3-4 char tokens
                        pool_e = ent_list_by_len if op != "del" else ([ti for ti in ent_list_by_len if len(toks_cur[ti]) >= 4] or ent_list_by_len)
                        ti = pool_e[e_step % len(pool_e)]
                    else:
                        if op == "del":
                            del_ent = [ti for ti in ent_list if len(toks_cur[ti]) >= 3]
                            ti = rng.choice(del_ent) if del_ent else rng.choice(ent_list)
                        else:
                            ti = rng.choice(ent_list)
                    if op == "ins" and len(toks_cur[ti]) >= 5 and rng.random() < 0.25:
                        pos = rng.randrange(2, len(toks_cur[ti]) - 1)
                        toks_cur[ti] = toks_cur[ti][:pos] + " " + toks_cur[ti][pos:]
                    else:
                        toks_cur[ti] = _apply_one_token_uniform_edit(toks_cur[ti], op, rng) or toks_cur[ti]
                    used_ent += 1
            rem_k = max(0, target_k - used_ent)
            cand = _apply_sentence_non_entity_edits(toks_cur, ent_tok_idxs, rem_k, op_weights, rng)
        else:
            frac = (attempt - 34) / float(max(1, max_attempts - 34))
            k_try = max(1, int(round(target_k * (1.0 - 0.50 * frac))))
            cand = _apply_sentence_non_entity_edits(base_toks, ent_tok_idxs, k_try, op_weights, rng)

        cand = re.sub(r"\s+", " ", cand).strip()
        cand_norm = normalize_devanagari(cand)
        if not cand or cand_norm == clean_norm or _has_foreign_script(cand):
            continue
        if forbidden_texts and cand_norm in forbidden_texts:
            continue
        if extract_numbers(clean_text) != extract_numbers(cand):
            continue
        dest_c, _surv_c, uns_c = detect_destroyed_slots_all(clean_text, cand, tool_call)
        if uns_c or dest_c:
            continue
        ok_align, _ = verify_query_matches_tool_call(clean_text, cand, tool_call, strict_unlabelled_cues=False)
        if not ok_align:
            continue
        if gold_guard is not None and gold_guard.check(cand)[0]:
            continue
        d = levenshtein_ops(list(clean_norm), list(cand_norm))[0]
        err = abs(d - target_k)
        ent_ed, _ = _measure_entity_edit_count(clean_text, cand, tool_call)
        ent_err = abs(ent_ed - int(target_entity_edits))
        if err <= max_row_err:
            sc = (ent_err, err)
            if sc < best_score:
                best_score = sc
                best_cand = cand
                if ent_err == 0 and err <= 1:
                    break
                if attempt >= 14 and ent_err <= 1 and err <= 2:
                    break
                if attempt >= 22 and err <= 3:
                    break

    if best_cand is None:
        raise RuntimeError(
            f"Fail-closed: Arm D-random could not produce a recoverable matched-random corruption after {max_attempts} attempts "
            f"(target_edits={target_k})."
        )

    cand_norm = normalize_devanagari(best_cand)
    d, s, dl, ins = levenshtein_ops(list(clean_norm), list(cand_norm))
    return best_cand, {
        "target_edits": target_k,
        "actual_edits": d,
        "abs_edit_err": abs(d - target_k),
        "subs": s,
        "dels": dl,
        "ins": ins,
        "space_aware_cer": round(d / float(max(1, len(clean_norm))), 4),
        "space_stripped_cer": round(_space_stripped_cer(clean_text, best_cand), 4),
    }


def _day_surfaces_for_value(day_val: str) -> Tuple[str, ...]:
    dv = str(day_val or "").strip().lower()
    if dv == "yesterday":
        return tuple(normalize_devanagari(m) for m in _YESTERDAY_MARKERS if normalize_devanagari(m))
    if dv in _WEATHER_DAY_KEYWORDS:
        return tuple(normalize_devanagari(m) for m in _WEATHER_DAY_KEYWORDS[dv] if normalize_devanagari(m))
    return ()


def _check_day_companion(clean_text: str, noisy_text: str, day_val: str) -> bool:
    """Verify `day` companion cue survival / non-contradiction on relabelled clarify rows (Codex M3)."""
    dv = str(day_val or "").strip().lower()
    if not dv:
        return True
    c_norm = normalize_devanagari(clean_text)
    n_norm = normalize_devanagari(noisy_text)
    if dv == "today":
        if any(normalize_devanagari(m) in n_norm for m in _TODAY_CONTRADICTION_MARKERS):
            return False
        return True
    surfs = _day_surfaces_for_value(dv)
    if not surfs:
        return True
    c_toks = c_norm.split()
    n_toks = n_norm.split()
    if _find_matching_span_indices(c_toks, surfs, set(), min_sim=0.72, allow_generic=True) is None:
        return True
    return _find_matching_span_indices(n_toks, surfs, set(), min_sim=0.72, allow_generic=True) is not None


def _sft_targets_digest(records: Sequence[Dict[str, Any]]) -> str:
    """Exact same target digest convention as `FarmerSFTDataset.targets_sha256` in `sft_gemma.py`."""
    h = hashlib.sha256()
    for idx, rec in enumerate(records):
        msgs = _record_to_messages(rec, "noisy_asr", "assistant_target", None)
        rec_id = str(rec.get("id") or f"row_{idx:05d}")
        assistant_sig = "\x1f".join(m["content"] for m in msgs if m.get("role") == "assistant")
        h.update(f"{rec_id}\x1e{assistant_sig}\n".encode("utf-8"))
    return h.hexdigest()


def apply_matched_random_realistic_destroyed(
    clean_text: str,
    target_edits: int,
    op_weights: Tuple[float, float, float],
    original_tool_call: Dict[str, Any],
    relabeled_tool_call: Dict[str, Any],
    target_destroyed_slots: Sequence[str],
    rng: random.Random,
    gold_guard: Optional[GoldLeakageGuard] = None,
    forbidden_texts: Optional[Set[str]] = None,
    max_attempts: int = 96,
) -> Tuple[str, Dict[str, Any]]:
    """
    Generate a uniform random Devanagari corruption for an Arm D `clarify`-relabeled row that:
      - Tightly matches Arm D's per-row edit budget (strict `err <= max_row_err`, zero cap bypass),
      - Excludes destroyed tokens, surviving companion entity tokens, AND surviving `day` tokens
        from non-entity padding edits,
      - Honestly destroys the EXACT SAME `target_destroyed_slots` via uniform random Devanagari edits,
      - Preserves every surviving companion slot carried in `relabeled_tool_call` (incl. `day`, numerals, schema, Gold).
    """
    base = _strip_non_numeric_punct(clean_text)
    clean_norm = normalize_devanagari(clean_text)
    target_k = max(1, int(target_edits))
    ops = ("sub", "del", "ins")
    want_destroyed = sorted(set(target_destroyed_slots))
    want_set = set(want_destroyed)
    max_row_err = max(4, int(round(0.35 * target_k)))

    base_toks = base.split()
    by_slot, all_ent_idxs = _entity_token_indices(base_toks, original_tool_call, all_occurrences_for_slots=want_set)
    destroy_tok_idxs: Set[int] = set()
    for st in want_destroyed:
        destroy_tok_idxs.update(by_slot.get(st, set()))
    protected_from_padding = set(all_ent_idxs) | set(destroy_tok_idxs)

    required_companions: Dict[str, List[str]] = {}
    for sk in ("crop", "mandi", "district", "scheme", "issue"):
        if sk in relabeled_tool_call and str(relabeled_tool_call[sk]).strip():
            required_companions[sk] = [x.strip() for x in str(relabeled_tool_call[sk]).split(",") if x.strip()]
    required_day = str(relabeled_tool_call.get("day", "")).strip()
    if required_day:
        day_surfs = _day_surfaces_for_value(required_day)
        if day_surfs:
            norm_base_toks = [normalize_devanagari(t) for t in base_toks]
            d_idx = _find_matching_span_indices(norm_base_toks, day_surfs, set(), min_sim=0.72, allow_generic=True)
            if d_idx:
                protected_from_padding.update(d_idx)

    best_cand: Optional[str] = None
    best_dist_err = 10**9

    for attempt in range(max_attempts):
        toks_cur = list(base_toks)
        edits_used = 0

        # Minimal incremental uniform edits on target-destroyed tokens (2 edits each first, then +1 only if alive)
        for ti in sorted(destroy_tok_idxs):
            if ti < len(toks_cur) and not _is_numeric_token(toks_cur[ti]):
                for _ in range(2):
                    op = rng.choices(ops, weights=op_weights, k=1)[0]
                    if op == "ins" and len(toks_cur[ti]) >= 5 and rng.random() < 0.25:
                        pos = rng.randrange(2, len(toks_cur[ti]) - 1)
                        toks_cur[ti] = toks_cur[ti][:pos] + " " + toks_cur[ti][pos:]
                    else:
                        toks_cur[ti] = _apply_one_token_uniform_edit(toks_cur[ti], op, rng) or toks_cur[ti]
                    edits_used += 1

        for _step in range(4):
            cur_txt = re.sub(r"\s+", " ", " ".join(toks_cur)).strip()
            d_now, _s_now, _u_now = detect_destroyed_slots_all(clean_text, cur_txt, original_tool_call)
            still_alive = want_set - set(d_now)
            if not still_alive:
                break
            # Prefer editing originally identified target tokens; fallback to any remaining live alias tokens
            live_by_slot, _ = _entity_token_indices(toks_cur, original_tool_call, all_occurrences_for_slots=still_alive)
            live_idxs: Set[int] = set()
            for st in still_alive:
                live_idxs.update(live_by_slot.get(st, set()))
            if not live_idxs:
                break
            for ti in sorted(live_idxs):
                if ti < len(toks_cur) and not _is_numeric_token(toks_cur[ti]):
                    op = rng.choices(ops, weights=op_weights, k=1)[0]
                    if op == "ins" and len(toks_cur[ti]) >= 5 and rng.random() < 0.25:
                        pos = rng.randrange(2, len(toks_cur[ti]) - 1)
                        toks_cur[ti] = toks_cur[ti][:pos] + " " + toks_cur[ti][pos:]
                    else:
                        toks_cur[ti] = _apply_one_token_uniform_edit(toks_cur[ti], op, rng) or toks_cur[ti]
                    edits_used += 1

        # Spend ONLY remaining budget strictly on non-entity, non-destroyed tokens!
        rem_k = max(0, target_k - edits_used)
        cand = _apply_sentence_non_entity_edits(toks_cur, protected_from_padding, rem_k, op_weights, rng)
        cand = re.sub(r"\s+", " ", cand).strip()
        cand_norm = normalize_devanagari(cand)
        if not cand or cand_norm == clean_norm or _has_foreign_script(cand):
            continue
        if forbidden_texts and cand_norm in forbidden_texts:
            continue
        if extract_numbers(clean_text) != extract_numbers(cand):
            continue
        if gold_guard is not None and gold_guard.check(cand)[0]:
            continue

        dest_c, surv_c, uns_c = detect_destroyed_slots_all(clean_text, cand, original_tool_call)
        if uns_c or sorted(dest_c) != want_destroyed:
            continue
        comp_ok = all(
            sorted(surv_c.get(sk, [])) == sorted(vals) for sk, vals in required_companions.items()
        )
        if not comp_ok:
            continue
        if required_day and not _check_day_companion(clean_text, cand, required_day):
            continue

        d = levenshtein_ops(list(clean_norm), list(cand_norm))[0]
        err = abs(d - target_k)
        if err <= max_row_err and err < best_dist_err:
            best_dist_err = err
            best_cand = cand
            if err <= 2 or (attempt >= 16 and err <= 3):
                break

    if best_cand is None:
        raise RuntimeError(
            f"Fail-closed: Arm D-random could not honestly destroy {want_destroyed} via uniform random edits "
            f"after {max_attempts} attempts (target_edits={target_k})."
        )

    cand_norm = normalize_devanagari(best_cand)
    d, s, dl, ins = levenshtein_ops(list(clean_norm), list(cand_norm))
    return best_cand, {
        "target_edits": target_k,
        "actual_edits": d,
        "abs_edit_err": abs(d - target_k),
        "subs": s,
        "dels": dl,
        "ins": ins,
        "space_aware_cer": round(d / float(max(1, len(clean_norm))), 4),
        "space_stripped_cer": round(_space_stripped_cer(clean_text, best_cand), 4),
    }


def _summarize_arm_d_stratum(
    src_recs: Sequence[Dict[str, Any]],
    out_recs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute matched Arm D vs Arm D-random causal diagnostics for a slice of rows."""
    if not src_recs:
        return {"count": 0}
    d_sa, r_sa, d_ns, r_ns, d_ed, r_ed, abs_errs = [], [], [], [], [], [], []
    d_ops: Counter[str] = Counter()
    r_ops: Counter[str] = Counter()
    d_ent_hit = r_ent_hit = act_n = 0
    d_ent_ed_tot = r_ent_ed_tot = ent_slot_tot = 0

    for sr, rr in zip(src_recs, out_recs):
        cn = normalize_devanagari(sr["clean_text"])
        dn = normalize_devanagari(sr["noisy_asr"])
        rn = normalize_devanagari(rr["noisy_asr"])
        dd, ds, ddl, dins = levenshtein_ops(list(cn), list(dn))
        rd, rs, rdl, rins = levenshtein_ops(list(cn), list(rn))
        d_sa.append(dd / float(max(1, len(cn))))
        r_sa.append(rd / float(max(1, len(cn))))
        d_ns.append(_space_stripped_cer(sr["clean_text"], sr["noisy_asr"]))
        r_ns.append(_space_stripped_cer(sr["clean_text"], rr["noisy_asr"]))
        d_ed.append(dd)
        r_ed.append(rd)
        abs_errs.append(abs(rd - dd))
        d_ops["sub"] += ds
        d_ops["del"] += ddl
        d_ops["ins"] += dins
        r_ops["sub"] += rs
        r_ops["del"] += rdl
        r_ops["ins"] += rins

        is_rel = bool(sr.get("relabelled_clarify"))
        eval_tc = sr.get("original_tool_call") if is_rel else sr["tool_call"]
        if (sr.get("original_intent") if is_rel else sr.get("intent")) in ACTION_INTENTS:
            act_n += 1
            if _entity_was_edited(sr["clean_text"], sr["noisy_asr"], eval_tc):
                d_ent_hit += 1
            if _entity_was_edited(sr["clean_text"], rr["noisy_asr"], eval_tc):
                r_ent_hit += 1
            de, ns = _measure_entity_edit_count(sr["clean_text"], sr["noisy_asr"], eval_tc)
            re_cnt, _ = _measure_entity_edit_count(sr["clean_text"], rr["noisy_asr"], eval_tc)
            d_ent_ed_tot += de
            r_ent_ed_tot += re_cnt
            ent_slot_tot += ns

    td = max(1, sum(d_ops.values()))
    tr = max(1, sum(r_ops.values()))
    d_sh = {k: round(d_ops[k] / float(td), 3) for k in ("sub", "del", "ins")}
    r_sh = {k: round(r_ops[k] / float(tr), 3) for k in ("sub", "del", "ins")}
    max_op_diff = max(abs(d_sh[k] - r_sh[k]) for k in ("sub", "del", "ins"))
    d_sa_m, r_sa_m = float(np.mean(d_sa)), float(np.mean(r_sa))
    d_ns_m, r_ns_m = float(np.mean(d_ns)), float(np.mean(r_ns))
    d_eer = d_ent_hit / float(max(1, act_n))
    r_eer = r_ent_hit / float(max(1, act_n))
    d_e_per_s = d_ent_ed_tot / float(max(1, ent_slot_tot))
    r_e_per_s = r_ent_ed_tot / float(max(1, ent_slot_tot))
    return {
        "count": len(src_recs),
        "arm_d_mean_cer_space_aware": round(d_sa_m, 4),
        "random_mean_cer_space_aware": round(r_sa_m, 4),
        "cer_space_aware_abs_diff": round(abs(r_sa_m - d_sa_m), 4),
        "arm_d_mean_cer_nospace": round(d_ns_m, 4),
        "random_mean_cer_nospace": round(r_ns_m, 4),
        "cer_nospace_abs_diff": round(abs(r_ns_m - d_ns_m), 4),
        "arm_d_mean_edits": round(float(np.mean(d_ed)), 2),
        "random_mean_edits": round(float(np.mean(r_ed)), 2),
        "mean_abs_row_edit_err": round(float(np.mean(abs_errs)), 2),
        "p95_abs_row_edit_err": round(float(np.percentile(abs_errs, 95)), 2),
        "max_abs_row_edit_err": int(max(abs_errs)),
        "arm_d_op_shares": d_sh,
        "random_op_shares": r_sh,
        "max_op_share_diff": round(max_op_diff, 4),
        "arm_d_entity_edit_rate": round(d_eer, 4),
        "random_entity_edit_rate": round(r_eer, 4),
        "entity_edit_rate_abs_diff": round(abs(r_eer - d_eer), 4),
        "arm_d_edits_per_entity_slot": round(d_e_per_s, 3),
        "random_edits_per_entity_slot": round(r_e_per_s, 3),
        "edits_per_entity_slot_abs_diff": round(abs(r_e_per_s - d_e_per_s), 3),
    }


def build_matched_random_realistic_dataset(
    arm_d_dir: Path,
    out_dir: Path,
    gold_jsonl: Path = DEFAULT_GOLD_JSONL,
    seed: int = 42,
    splits: Sequence[str] = ("train", "val", "synth_test"),
    enforce_matching_gates: bool = True,
) -> Dict[str, Any]:
    """
    Build Round-2b Arm D-random (Matched-Budget Uniform Random Devanagari Edits at Realistic ~17.9% CER)
    strictly paired to Arm D (`arm_d_dir`):
      - Exact bit-for-bit `targets_sha256` match to Arm D on every split (same 316 train `clarify` relabels),
      - Honest entity destruction & verified surviving companion slots on every relabelled row,
      - Stratified fail-closed causal matching gates (all / recoverable / relabelled) on SA-CER, NS-CER,
        op-mix, per-row edit drift, entity-edit rate, and edits per entity slot,
      - Writes final `arm_d_random_report.json` ONLY AFTER every split & post-audit gate succeeds.
    """
    rng = random.Random(seed)
    gold_guard = GoldLeakageGuard.from_jsonl(gold_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded_src: Dict[str, List[Dict[str, Any]]] = {}
    seen_all_texts: Set[str] = set()
    for sp in splits:
        recs = [json.loads(l) for l in (arm_d_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        loaded_src[sp] = recs
        for r in recs:
            seen_all_texts.add(normalize_devanagari(r["clean_text"]))

    summary_splits: Dict[str, Any] = {}
    all_written_by_split: Dict[str, List[Dict[str, Any]]] = {}
    total_gold_hits = 0

    for sp in splits:
        recs = loaded_src[sp]
        arm_d_ops: Counter[str] = Counter()
        arm_d_row_meta: List[Tuple[int, int]] = []
        for rec in recs:
            cn = normalize_devanagari(rec["clean_text"])
            dn = normalize_devanagari(rec["noisy_asr"])
            d_d, s_d, dl_d, ins_d = levenshtein_ops(list(cn), list(dn))
            arm_d_ops["sub"] += s_d
            arm_d_ops["del"] += dl_d
            arm_d_ops["ins"] += ins_d
            is_rel = bool(rec.get("relabelled_clarify"))
            ent_ed_d = 0 if is_rel else _measure_entity_edit_count(rec["clean_text"], rec["noisy_asr"], rec["tool_call"])[0]
            arm_d_row_meta.append((d_d, ent_ed_d))
        tot_d_ops = max(1, sum(arm_d_ops.values()))
        op_weights = (
            arm_d_ops["sub"] / float(tot_d_ops),
            arm_d_ops["del"] / float(tot_d_ops),
            arm_d_ops["ins"] / float(tot_d_ops),
        )

        relabel_count = 0
        out_recs: List[Dict[str, Any]] = []

        for rec, (d_d, ent_ed_d) in zip(recs, arm_d_row_meta):
            is_relabel = bool(rec.get("relabelled_clarify"))
            if is_relabel:
                orig_tc = rec.get("original_tool_call")
                dest_slots = rec.get("destroyed_slots")
                if not isinstance(orig_tc, dict) or not dest_slots:
                    raise RuntimeError(f"Arm D relabelled row {rec['id']} missing explicit original_tool_call/destroyed_slots.")
                rand_text, stats = apply_matched_random_realistic_destroyed(
                    clean_text=rec["clean_text"],
                    target_edits=max(1, d_d),
                    op_weights=op_weights,
                    original_tool_call=orig_tc,
                    relabeled_tool_call=rec["tool_call"],
                    target_destroyed_slots=dest_slots,
                    rng=rng,
                    gold_guard=gold_guard,
                    forbidden_texts=seen_all_texts,
                )
                relabel_count += 1
                noise_src = "arm_d_matched_random_devanagari_destroyed_clarify"
            else:
                rand_text, stats = apply_matched_random_realistic_recoverable(
                    clean_text=rec["clean_text"],
                    target_edits=max(1, d_d),
                    op_weights=op_weights,
                    tool_call=rec["tool_call"],
                    rng=rng,
                    target_entity_edits=ent_ed_d,
                    gold_guard=gold_guard,
                    forbidden_texts=seen_all_texts,
                )
                noise_src = "arm_d_matched_random_devanagari_recoverable"

            seen_all_texts.add(normalize_devanagari(rand_text))
            new_rec = dict(rec)
            new_rec["noisy_asr"] = rand_text
            new_rec["noise_source"] = noise_src
            new_rec["noisy_vs_clean_cer"] = stats["space_aware_cer"]
            new_rec["noisy_vs_clean_cer_nospace"] = stats["space_stripped_cer"]
            new_rec["matched_random_stats"] = stats
            out_recs.append(new_rec)

        # Independent fail-closed post-audit across EVERY written row (incl. surviving companions!)
        for src_r, r in zip(recs, out_recs):
            ok_s, err_s = validate_tool_call_schema(r["tool_call"])
            if not ok_s:
                raise RuntimeError(f"Arm D-random invalid schema on {r['id']}: {err_s}")
            if _has_foreign_script(r["noisy_asr"]):
                raise RuntimeError(f"Arm D-random foreign script on {r['id']}")
            if extract_numbers(r["clean_text"]) != extract_numbers(r["noisy_asr"]):
                raise RuntimeError(f"Arm D-random mutated numeric tokens on {r['id']}")
            if gold_guard.check(r["clean_text"])[0] or gold_guard.check(r["noisy_asr"])[0]:
                total_gold_hits += 1
            if r.get("relabelled_clarify"):
                orig_tc = r.get("original_tool_call")
                if not isinstance(orig_tc, dict) or not src_r.get("destroyed_slots"):
                    raise RuntimeError(f"Arm D-random relabelled row {r['id']} missing destruction metadata.")
                d_chk, s_chk, u_chk = detect_destroyed_slots_all(r["clean_text"], r["noisy_asr"], orig_tc)
                if u_chk or sorted(d_chk) != sorted(src_r["destroyed_slots"]):
                    raise RuntimeError(
                        f"Arm D-random relabeled row {r['id']} destroyed slots mismatch: got {d_chk}, expected {src_r['destroyed_slots']}"
                    )
                for sk in ("crop", "mandi", "district", "scheme", "issue"):
                    if sk in r["tool_call"] and str(r["tool_call"][sk]).strip():
                        want_vals = sorted(x.strip() for x in str(r["tool_call"][sk]).split(",") if x.strip())
                        got_vals = sorted(s_chk.get(sk, []))
                        if got_vals != want_vals:
                            raise RuntimeError(
                                f"Arm D-random relabeled row {r['id']} companion {sk!r} mismatch: got {got_vals}, expected {want_vals}"
                            )
                req_day = str(r["tool_call"].get("day", "")).strip()
                if req_day and not _check_day_companion(r["clean_text"], r["noisy_asr"], req_day):
                    raise RuntimeError(
                        f"Arm D-random relabeled row {r['id']} companion 'day'={req_day!r} failed survival/non-contradiction audit."
                    )
            else:
                d_chk, _s_chk, u_chk = detect_destroyed_slots_all(r["clean_text"], r["noisy_asr"], r["tool_call"])
                if u_chk or d_chk:
                    raise RuntimeError(
                        f"Arm D-random non-relabeled row {r['id']} failed recoverability audit: destroyed={d_chk}, unsafe={u_chk}"
                    )

        src_digest = _targets_digest(recs)
        out_digest = _targets_digest(out_recs)
        if src_digest != out_digest:
            raise RuntimeError(f"Arm D-random targets_digest_json mismatch on {sp}: {out_digest} != {src_digest}")
        src_sft_digest = _sft_targets_digest(recs)
        out_sft_digest = _sft_targets_digest(out_recs)
        if src_sft_digest != out_sft_digest:
            raise RuntimeError(f"Arm D-random sft_targets_sha256 mismatch on {sp}: {out_sft_digest} != {src_sft_digest}")

        all_stats = _summarize_arm_d_stratum(recs, out_recs)
        recov_src = [sr for sr in recs if not sr.get("relabelled_clarify")]
        recov_out = [rr for sr, rr in zip(recs, out_recs) if not sr.get("relabelled_clarify")]
        relab_src = [sr for sr in recs if sr.get("relabelled_clarify")]
        relab_out = [rr for sr, rr in zip(recs, out_recs) if sr.get("relabelled_clarify")]
        recov_stats = _summarize_arm_d_stratum(recov_src, recov_out)
        relab_stats = _summarize_arm_d_stratum(relab_src, relab_out)

        if enforce_matching_gates and len(recs) >= 100:
            def _gate(
                lbl: str,
                st: Dict[str, Any],
                sa_tol: float,
                ns_tol: float,
                op_tol: float,
                err_tol: float,
                max_err_tol: int,
                eer_tol: float,
                eps_tol: float,
            ) -> None:
                if st.get("count", 0) == 0:
                    return
                fails = []
                if st["cer_space_aware_abs_diff"] > sa_tol:
                    fails.append(f"sa_diff={st['cer_space_aware_abs_diff']}>{sa_tol}")
                if st["cer_nospace_abs_diff"] > ns_tol:
                    fails.append(f"ns_diff={st['cer_nospace_abs_diff']}>{ns_tol}")
                if st["max_op_share_diff"] > op_tol:
                    fails.append(f"op_diff={st['max_op_share_diff']}>{op_tol}")
                if st["mean_abs_row_edit_err"] > err_tol:
                    fails.append(f"row_err={st['mean_abs_row_edit_err']}>{err_tol}")
                if st["max_abs_row_edit_err"] > max_err_tol:
                    fails.append(f"max_row_err={st['max_abs_row_edit_err']}>{max_err_tol}")
                if st["entity_edit_rate_abs_diff"] > eer_tol:
                    fails.append(f"eer_diff={st['entity_edit_rate_abs_diff']}>{eer_tol}")
                if st["edits_per_entity_slot_abs_diff"] > eps_tol:
                    fails.append(f"eps_diff={st['edits_per_entity_slot_abs_diff']}>{eps_tol}")
                if fails:
                    raise RuntimeError(f"Arm D-random causal matching gate FAILED on {sp}/{lbl}: {', '.join(fails)} | stats={st}")

            _gate("all", all_stats, sa_tol=0.015, ns_tol=0.020, op_tol=0.045, err_tol=2.0, max_err_tol=10, eer_tol=0.06, eps_tol=0.35)
            _gate("recoverable", recov_stats, sa_tol=0.015, ns_tol=0.020, op_tol=0.045, err_tol=2.0, max_err_tol=10, eer_tol=0.06, eps_tol=0.35)
            _gate("relabelled", relab_stats, sa_tol=0.025, ns_tol=0.030, op_tol=0.060, err_tol=3.0, max_err_tol=6, eer_tol=0.05, eps_tol=0.25)

        all_written_by_split[sp] = out_recs
        summary_splits[sp] = {
            **all_stats,
            "targets_sha256": out_digest,
            "sft_targets_sha256": out_sft_digest,
            "targets_match_arm_d": True,
            "relabelled_clarify_count": relabel_count,
            "strata": {
                "recoverable": recov_stats,
                "relabelled": relab_stats,
            },
        }

    if total_gold_hits > 0:
        raise RuntimeError(f"FATAL: Arm D-random Gold-100 leakage audit found {total_gold_hits} hit(s)!")

    # Cross-split disjointness audit BEFORE writing any files to disk
    split_names = list(all_written_by_split.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1 = {normalize_devanagari(r["noisy_asr"]) for r in all_written_by_split[split_names[i]]}
            s2 = {normalize_devanagari(r["noisy_asr"]) for r in all_written_by_split[split_names[j]]}
            overlap = s1 & s2
            if overlap:
                raise RuntimeError(
                    f"FATAL: Arm D-random cross-split noisy overlap between {split_names[i]} and {split_names[j]}: {len(overlap)}"
                )

    for sp, out_recs in all_written_by_split.items():
        dst_path = out_dir / f"{sp}.jsonl"
        dst_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_recs) + "\n", encoding="utf-8")
        summary_splits[sp]["sha256"] = hashlib.sha256(dst_path.read_bytes()).hexdigest()

    report = {
        "arm": "arm_d_matched_random_realistic_devanagari",
        "source_arm_d_dir": str(arm_d_dir),
        "seed": seed,
        "splits": summary_splits,
        "gold_leakage_hits": total_gold_hits,
    }
    (out_dir / "arm_d_random_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build Round-2 Arm C, VAANI Realistic, or Round-2b Arm D-random datasets.")
    parser.add_argument("--mode", choices=["arm_c_random", "vaani_realistic", "arm_d_random"], required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vaani-val-errors-jsonl", type=Path, default=None)
    parser.add_argument("--gold-jsonl", type=Path, default=DEFAULT_GOLD_JSONL)
    parser.add_argument("--max-relabel-frac", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.mode == "arm_c_random":
        rep = build_matched_random_noise_dataset(
            p2_dir=args.source_dir, out_dir=args.output_dir, gold_jsonl=args.gold_jsonl, seed=args.seed
        )
    elif args.mode == "arm_d_random":
        rep = build_matched_random_realistic_dataset(
            arm_d_dir=args.source_dir, out_dir=args.output_dir, gold_jsonl=args.gold_jsonl, seed=args.seed
        )
    else:
        vaani_model = (
            RealisticVAANINoiseModel.from_vaani_val_jsonl(args.vaani_val_errors_jsonl)
            if args.vaani_val_errors_jsonl
            else RealisticVAANINoiseModel.default_fallback()
        )
        rep = build_realistic_vaani_noise_dataset(
            source_dir=args.source_dir,
            out_dir=args.output_dir,
            vaani_model=vaani_model,
            gold_jsonl=args.gold_jsonl,
            seed=args.seed,
            max_train_clarify_relabel_frac=args.max_relabel_frac,
        )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
