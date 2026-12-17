"""
Layer-1 ASR Diagnostic Evaluator (Zero Black Boxes).
Computes:
  1. WER  - Word Error Rate (after Devanagari-safe normalization)
  2. CER  - Character Error Rate (invariant to compound whitespace splits like "नागौर" vs "ना गोर")
  3. SFR  - Script Fidelity Rate (fraction of alphabetic hypothesis chars in Devanagari U+0900..U+097F)
  4. DEER - Domain-Entity Error Rate (miss rate on critical farmer slots: crops, mandis, schemes, digits)
"""

import re
import unicodedata
from typing import Dict, Iterable, List, Sequence, Tuple


def normalize_devanagari(text: str) -> str:
    """NFC-normalize and strip VAANI markup ({gloss}, <tag>, [tag], --) and punctuation."""
    t = unicodedata.normalize("NFC", text or "")
    # Remove inline VAANI annotations: <noise>, </noise>, [breathing], {building}
    t = re.sub(r"<[^>]+>|\[[^\]]+\]|\{[^}]+\}", " ", t)
    # Remove disfluency dashes, Devanagari danda (।, ॥), and ASCII punctuation
    t = re.sub(r"[।॥,.?!;:'\"()\-_/\\]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t


def levenshtein_ops(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int, int]:
    """
    Exact dynamic-programming edit distance returning (distance, subs, dels, ins).
    Same DP pattern as NeetCode Edit Distance!
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # deletion
                dp[i][j - 1] + 1,        # insertion
                dp[i - 1][j - 1] + cost, # substitution / match
            )

    # Backtrack to break errors into substitutions, deletions, insertions
    i, j = n, m
    subs = dels = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return dp[n][m], subs, dels, ins


def script_fidelity_rate(text: str) -> float:
    """Fraction of alphabetic characters in the Devanagari block (U+0900..U+097F)."""
    alpha = [ch for ch in (text or "") if ch.isalpha()]
    if not alpha:
        return 1.0
    dev = sum(1 for ch in alpha if "\u0900" <= ch <= "\u097F")
    return dev / len(alpha)


def evaluate_asr(
    refs: List[str],
    hyps: List[str],
    domain_entities: List[Iterable[str]] = None,
) -> Dict[str, float]:
    """
    Corpus-level (micro-averaged) WER, CER, SFR, and optional Domain-Entity Error Rate.
    Why micro-average? Dividing total edits by total ref words avoids letting 1-word
    utterances dominate the corpus score.
    """
    assert len(refs) == len(hyps), "refs and hyps must have equal length"
    tot_w_edits = tot_w_ref = tot_sub = tot_del = tot_ins = 0
    tot_c_edits = tot_c_ref = 0
    tot_alpha = tot_dev = 0
    ent_total = ent_missed = 0

    for idx, (r_raw, h_raw) in enumerate(zip(refs, hyps)):
        r = normalize_devanagari(r_raw)
        h = normalize_devanagari(h_raw)

        rw, hw = r.split(), h.split()
        dist_w, s, d, ins = levenshtein_ops(rw, hw)
        tot_w_edits += dist_w
        tot_w_ref += len(rw)
        tot_sub += s
        tot_del += d
        tot_ins += ins

        rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
        dist_c, _, _, _ = levenshtein_ops(rc, hc)
        tot_c_edits += dist_c
        tot_c_ref += len(rc)

        for ch in h_raw or "":
            if ch.isalpha():
                tot_alpha += 1
                if "\u0900" <= ch <= "\u097F":
                    tot_dev += 1

        if domain_entities is not None:
            for ent in domain_entities[idx]:
                ent_n = normalize_devanagari(ent)
                if not ent_n:
                    continue
                ent_total += 1
                # Strict entity survival check (also check spaceless match for compound splits)
                if ent_n not in h and ent_n.replace(" ", "") not in h.replace(" ", ""):
                    ent_missed += 1

    out = {
        "wer": tot_w_edits / max(1, tot_w_ref),
        "cer": tot_c_edits / max(1, tot_c_ref),
        "sfr": tot_dev / max(1, tot_alpha),
        "subs": tot_sub,
        "dels": tot_del,
        "ins": tot_ins,
        "ref_words": tot_w_ref,
    }
    if domain_entities is not None and ent_total > 0:
        out["entity_error_rate"] = ent_missed / ent_total
        out["entities_missed"] = ent_missed
        out["entities_total"] = ent_total
    return out


if __name__ == "__main__":
    # Quick self-test showing why CER & DEER catch what WER hides!
    refs = ["आज नागौर मंडी में जीरा रो भाव कांई चाल रह्यो है?"]
    hyps = ["आज ना गोर मंडी में जी रा रो भाओ काई चल रियो है"]
    ents = [["नागौर", "जीरा", "मंडी"]]
    res = evaluate_asr(refs, hyps, ents)
    print("Self-test:", res)
    assert res["cer"] < res["wer"], "Expected CER < WER on compound-split Devanagari errors"
    assert res["sfr"] == 1.0, "Expected 100% Devanagari script fidelity"
    print("✓ eval_asr.py self-test passed!")
