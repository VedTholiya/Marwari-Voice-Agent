"""Unit tests for Layer-1 ASR diagnostics (WER, CER, SFR, DEER)."""

import pytest

from src.asr.eval_asr import (
    evaluate_asr,
    levenshtein_ops,
    normalize_devanagari,
    script_fidelity_rate,
)


def test_normalize_devanagari_strips_vaani_markup_and_punctuation():
    raw = "<noise> कोई पुरानी सी बिल्डिंग {building} -- [breathing] पांच दस! </noise>।"
    assert normalize_devanagari(raw) == "कोई पुरानी सी बिल्डिंग पांच दस"


def test_levenshtein_ops_counts_sub_del_ins_exactly():
    dist, subs, dels, ins = levenshtein_ops(["a", "b", "c"], ["a", "x", "c", "d"])
    assert (dist, subs, dels, ins) == (2, 1, 0, 1)


def test_script_fidelity_rate_distinguishes_devanagari_and_latin():
    assert script_fidelity_rate("नागौर मंडी") == 1.0
    assert script_fidelity_rate("nagaur mandi") == 0.0
    assert 0.0 < script_fidelity_rate("नागौर jeera") < 1.0


def test_evaluate_asr_compound_split_and_deer():
    refs = ["आज नागौर मंडी में जीरा रो भाव कांई चाल रह्यो है?"]
    hyps = ["आज ना गोर मंडी में जी रा रो भाओ काई चल रियो है"]
    ents = [["नागौर", "जीरा", "मंडी"]]

    res = evaluate_asr(refs, hyps, ents)
    assert res["cer"] < res["wer"]
    assert res["sfr"] == 1.0
    # "जीरा" survives compound-split "जी रा" (spaceless match), while "नागौर" -> "ना गोर" (ौ -> ो) is caught as missed
    assert res["entities_total"] == 3
    assert res["entities_missed"] == 1
    assert res["entity_error_rate"] == pytest.approx(1 / 3)


def test_evaluate_asr_catches_missed_domain_entity():
    refs = ["आज नागौर मंडी में जीरा रो भाव बताओ"]
    hyps = ["आज नागौर मंडी में हीरा रो भाव बताओ"]  # जीरा -> हीरा substitution
    ents = [["नागौर", "जीरा"]]

    res = evaluate_asr(refs, hyps, ents)
    assert res["entities_missed"] == 1
    assert res["entity_error_rate"] == pytest.approx(0.5)
