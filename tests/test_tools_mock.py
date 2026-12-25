"""Offline unit tests for deterministic Rajasthan farmer tools and adversarial grounding checks."""

from __future__ import annotations

import json
from pathlib import Path

from src.evals.tools_mock import (
    ACTION_INTENTS,
    MANDI_OFFSETS,
    execute_tool_call,
    extract_numbers,
    format_tool_result,
    validate_tool_call_schema,
    verify_reply_grounded,
)

GOLD_JSONL = Path(__file__).resolve().parents[1] / "marwari_gold_eval_kit" / "marwari_gold_100_prompts.jsonl"


def test_mandi_price_single_multi_yesterday_msp_and_quantity_total():
    res = execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"})
    assert res["status"] == "ok"
    assert len(res["quotes"]) == 1
    assert res["quotes"][0]["modal_price"] == 24500

    # Yesterday quote MUST subtract delta (24500 - 450 = 24050) rather than repeating today's price
    res_yest = execute_tool_call(
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "yesterday"}
    )
    assert res_yest["status"] == "ok"
    assert res_yest["quotes"][0]["modal_price"] == 24050
    assert res_yest["quotes"][0]["day"] == "yesterday"
    assert "change_vs_yesterday" not in res_yest["quotes"][0]

    # MSP without mandi returns ONLY official MSP (no fabricated state market modal price)
    res_msp = execute_tool_call({"intent": "mandi_price", "crop": "wheat", "price_type": "msp"})
    assert res_msp["status"] == "ok"
    assert res_msp["quotes"][0]["msp_inr_per_qtl"] == 2425
    assert "modal_price" not in res_msp["quotes"][0]

    # Every mandi offset must be strictly distinct (e.g. sumerpur != bharatpur)
    assert len(set(MANDI_OFFSETS.values())) == len(MANDI_OFFSETS)

    # Cross-mandi comparison must yield distinct grounded prices
    res_cmp = execute_tool_call(
        {"intent": "mandi_price", "crop": "jeera", "mandi": "barmer,nagaur", "day": "today"}
    )
    assert res_cmp["status"] == "ok"
    assert len(res_cmp["quotes"]) == 2
    assert res_cmp["quotes"][0]["modal_price"] != res_cmp["quotes"][1]["modal_price"]

    # Quantity total calculation
    res_qty = execute_tool_call(
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "quantity_qtl": 15}
    )
    assert res_qty["quotes"][0]["estimated_total_inr"] == 15 * 24500


def test_weather_horizons_multi_district_and_multi_scheme():
    w_today = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "today"})
    w_tom = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "tomorrow"})
    w_night = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "tonight"})
    w_3d = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "days": 3})

    assert w_today["min_temp_c"] != w_tom["min_temp_c"] or w_today["rain_prob_pct"] != w_tom["rain_prob_pct"]
    assert w_night["day"] == "tonight" and "night_temp_c" in w_night
    assert w_3d["day"] == "next_3_days"
    assert w_3d["forecast_days"] == 3
    assert len(w_3d["daily_forecast"]) == 3

    # Multi-district weather returns all districts (not silently dropping the second)
    w_multi = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur,nagaur", "day": "today"})
    assert w_multi["status"] == "ok" and len(w_multi["forecasts"]) == 2

    # Multi-scheme lookup returns all requested schemes
    s_multi = execute_tool_call({"intent": "govt_scheme", "scheme": "pm_kisan,pmfby", "query": "general"})
    assert s_multi["status"] == "ok" and len(s_multi["schemes"]) == 2


def test_strict_schema_validation_rejects_nested_extra_invalid_qty_and_missing_issue():
    # Nested wrapper keys rejected
    ok, err = validate_tool_call_schema(
        {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "slots": {"day": "yesterday"}}
    )
    assert not ok and "slots" in (err or "")

    ok_w, _ = validate_tool_call_schema({"intent": "mandi_price", "name": "x", "arguments": {}})
    assert not ok_w

    # Unknown extra key rejected
    res_extra = execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "bogus": 1})
    assert res_extra["status"] == "invalid"

    # Negative, zero, infinite, and huge quantity_qtl rejected cleanly without OverflowError
    for bad_qty in (-5, 0, 1e999, float("nan"), True):
        res_bad = execute_tool_call(
            {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "quantity_qtl": bad_qty}
        )
        assert res_bad["status"] == "invalid"

    # Missing issue in crop_advisory -> missing_slot (not not_found)
    res_no_issue = execute_tool_call({"intent": "crop_advisory", "crop": "jeera"})
    assert res_no_issue["status"] == "missing_slot" and res_no_issue["missing"] == ["issue"]

    # Ambiguous substring issue "a" MUST NOT match blight/aphids
    res_a = execute_tool_call({"intent": "crop_advisory", "crop": "jeera", "issue": "a"})
    assert res_a["status"] == "not_found"


def test_not_found_and_non_action_intents():
    missing_crop = execute_tool_call({"intent": "mandi_price", "crop": "dragonfruit", "mandi": "nagaur"})
    assert missing_crop["status"] == "not_found"

    missing_dist = execute_tool_call({"intent": "weather_forecast", "district": "atlantis"})
    assert missing_dist["status"] == "not_found"

    clarify = execute_tool_call({"intent": "clarify", "missing": ["crop"]})
    assert clarify["status"] == "no_tool_needed"

    refuse = execute_tool_call({"intent": "out_of_scope", "reason": "non_agriculture"})
    assert refuse["status"] == "no_tool_needed"


def test_all_100_gold_prompts_execute_cleanly_in_tools_mock():
    """Verify every single gold eval prompt's expected_slots passes strict schema and executes cleanly."""
    rows = [json.loads(line) for line in GOLD_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 100
    for rec in rows:
        call = {"intent": rec["intent"], **rec["expected_slots"]}
        ok, err = validate_tool_call_schema(call)
        assert ok, f"{rec['id']} failed schema validation: {err} ({call})"
        res = execute_tool_call(call)
        if rec["intent"] in ACTION_INTENTS:
            assert res["status"] == "ok", f"{rec['id']} failed in tools_mock: {res}"
            wrapped = format_tool_result(res)
            assert wrapped.startswith("<tool_result>") and wrapped.endswith("</tool_result>")
        else:
            assert res["status"] == "no_tool_needed"


def test_verify_reply_grounded_blocks_all_adversarial_bypasses():
    res_jeera = execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"})
    ok, bad = verify_reply_grounded("नागौर मंडी में आज जीरा 24,500 रुपया क्विंटल है।", res_jeera)
    assert ok and bad == []

    # Devanagari digits matching grounded value should pass
    ok_dev, bad_dev = verify_reply_grounded("आज जीरा रो भाव २४५०० रुपया है।", res_jeera)
    assert ok_dev and bad_dev == []

    # Invented price MUST fail
    ok_halluc, bad_halluc = verify_reply_grounded("आज जीरा 31500 रुपया क्विंटल है।", res_jeera)
    assert not ok_halluc and "31500" in bad_halluc

    # B2/B3: Spelled-out Hindi/Marwari number words MUST fail
    ok_spelled, _ = verify_reply_grounded("जीरा बत्तीस हजार रुपया क्विंटल है।", res_jeera)
    assert not ok_spelled
    ok_spelled2, _ = verify_reply_grounded("भाव पचास हजार रुपया है।", res_jeera)
    assert not ok_spelled2

    # M5: arrival_qtl (4200) cited as price, wrong unit (रुपया किलो), swapped min/max, wrong trend direction
    assert not verify_reply_grounded("नागौर में जीरा 4200 रुपया क्विंटल है।", res_jeera)[0]
    assert not verify_reply_grounded("नागौर में जीरा 24500 रुपया किलो है।", res_jeera)[0]
    assert not verify_reply_grounded(
        "कम सूं कम 25800 अर ऊपर 23200 रुपया क्विंटल है।", res_jeera
    )[0]
    assert not verify_reply_grounded("आज जीरा रो भाव 450 रुपया घट्यो है।", res_jeera)[0]

    # B3/M5: Metadata snapshot_date (2026-12-25) MUST NOT authorize numbers in not_found replies
    res_nf = execute_tool_call({"intent": "mandi_price", "crop": "kiwi", "mandi": "nagaur"})
    assert not verify_reply_grounded("भाव 2026 रुपया क्विंटल है।", res_nf)[0]
    assert not verify_reply_grounded("भाव 25 रुपया क्विंटल है।", res_nf)[0]
    # Fabricated qualitative claim on not_found district MUST fail
    res_w_nf = execute_tool_call({"intent": "weather_forecast", "district": "shimla"})
    assert not verify_reply_grounded("शिमला में बारिश पक्की आवसी।", res_w_nf)[0]
    # Honest unavailability reply on not_found MUST pass
    assert verify_reply_grounded("माफ करजो सा, शिमला खातिर आज रो मौसम अनुमान उपलब्ध कोनी है।", res_w_nf)[0]

    # B3: missing_slot MUST NOT allow user query digits (15) to authorize a fake price
    res_ms = execute_tool_call({"intent": "mandi_price", "crop": "jeera"})
    assert not verify_reply_grounded("भाव 15 रुपया क्विंटल है।", res_ms, user_text="15 क्विंटल जीरा")[0]

    # B3: Weather sign preservation (-9 vs 9) and field binding (max_temp=24 vs rain_prob=15)
    res_w = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "today"})
    assert not verify_reply_grounded("तापमान -9 डिग्री रहसी।", res_w)[0]
    assert not verify_reply_grounded("बारिश री संभावना 24 परसेंट है।", res_w)[0]
    assert verify_reply_grounded(
        "जोधपुर में न्यूनतम तापमान 9 डिग्री अर अधिकतम 24 डिग्री रहसी, बारिश री संभावना 15 परसेंट है।",
        res_w,
    )[0]

    # B3: PM-KISAN installment field mismatch (6000 annual vs 2000 installment)
    res_pmk = execute_tool_call({"intent": "govt_scheme", "scheme": "pm_kisan", "query": "installment_amount"})
    assert not verify_reply_grounded("हर किस्त में 6000 रुपया मिलै है।", res_pmk)[0]
    assert verify_reply_grounded(
        "पीएम-किसान में हर साल 6000 रुपया, हर किस्त में 2000 रुपया मिलै है।", res_pmk
    )[0]

    # M5: Malformed decimals (.5), bad comma grouping (1,5), ungrounded lakh (1 लाख) MUST fail
    assert not verify_reply_grounded("आज भाव .5 रुपया है।", res_jeera)[0]
    assert not verify_reply_grounded("आज भाव 1,5 रुपया है।", res_jeera)[0]
    assert not verify_reply_grounded("आज भाव 1 लाख रुपया है।", res_jeera)[0]

    # Valid KCC 3 लाख IS allowed because kcc has subvention_limit_lakh=3 / subvention_limit_inr=300000
    res_kcc = execute_tool_call({"intent": "govt_scheme", "scheme": "kcc", "query": "subvention"})
    assert verify_reply_grounded("केसीसी में 3 लाख रुपया तक 4 परसेंट प्रभावी ब्याज लागै है।", res_kcc)[0]
    assert not verify_reply_grounded("केसीसी में 5 लाख रुपया तक लोन मिलै है।", res_kcc)[0]

    # Verb "दो" ("जानकारी दो") MUST NOT trigger spelled-number false positive
    ok_verb, bad_verb = verify_reply_grounded(
        "पीएम-किसान पोर्टल पे अपना रजिस्ट्रेशन नंबर डाल के जानकारी चेक करो।", res_pmk
    )
    assert ok_verb and bad_verb == []

    assert extract_numbers("1.50% और २,००० रुपया -9 और 10-12") == {"1.5", "2000", "-9", "10", "12"}


def test_reaudit_counterexamples_advisory_lakh_weather_swap_and_not_found():
    # Codex B4 / Claude M5: 75% WP concentration MUST NOT pass as 75 ग्राम dosage!
    res_adv = execute_tool_call({"intent": "crop_advisory", "crop": "jeera", "issue": "blight"})
    assert not verify_reply_grounded("जीरा में 75 ग्राम मैन्कोजेब प्रति लीटर पानी में छिड़कें।", res_adv)[0]
    # Valid dosage with idiomatic "एक लीटर" MUST pass (Claude M6)
    assert verify_reply_grounded("जीरा में मैन्कोजेब 75% WP 2 ग्राम एक लीटर पानी में घोलकर छिड़कें।", res_adv)[0]

    # Codex M5 / Claude M5: delta alone (450), per kg, swapped min/max, MSP swap, mandi swap, trend "गिर"
    res_jeera = execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"})
    assert not verify_reply_grounded("जीरा रो आज भाव 450 रुपया है।", res_jeera)[0]
    assert not verify_reply_grounded("जीरा रो भाव 24500 रुपये प्रति kg है।", res_jeera)[0]
    assert not verify_reply_grounded("जीरा रो न्यूनतम भाव 25800 रुपया है।", res_jeera)[0]
    assert not verify_reply_grounded("जीरा रो भाव 450 रुपया गिर गयो।", res_jeera)[0]

    res_wheat = execute_tool_call({"intent": "mandi_price", "crop": "wheat", "mandi": "nagaur", "day": "today", "price_type": "msp"})
    assert not verify_reply_grounded("नागौर में गेहूं रो एमएसपी 2620 रुपया क्विंटल है।", res_wheat)[0]
    assert verify_reply_grounded("नागौर में गेहूं रो एमएसपी 2425 अर बाजार भाव 2620 रुपया क्विंटल है।", res_wheat)[0]

    # Swapped Barmer (24320) vs Nagaur (24500) prices MUST be caught
    res_cmp = execute_tool_call({"intent": "mandi_price", "crop": "jeera", "mandi": "barmer,nagaur", "day": "today"})
    assert not verify_reply_grounded("बाड़मेर में जीरा 24500 अर नागौर में 24320 रुपया क्विंटल है।", res_cmp)[0]
    assert verify_reply_grounded("बाड़मेर में जीरा 24320 अर नागौर में 24500 रुपया क्विंटल है।", res_cmp)[0]

    # Codex M6 / Claude M6: KCC 7 लाख rejected, Gopal Credit Card 1 लाख accepted
    res_kcc = execute_tool_call({"intent": "govt_scheme", "scheme": "kcc", "query": "subvention"})
    assert not verify_reply_grounded("केसीसी में कर्ज सीमा 7 लाख रुपया है।", res_kcc)[0]
    res_gopal = execute_tool_call({"intent": "govt_scheme", "scheme": "gopal_credit_card", "query": "loan_limit"})
    assert verify_reply_grounded("गोपाल क्रेडिट कार्ड में कर्ज सीमा 1 लाख रुपया है।", res_gopal)[0]

    # PM-KISAN: installment count (3) != rupee amount, annual (6000) != installment (2000)
    res_pmk = execute_tool_call({"intent": "govt_scheme", "scheme": "pm_kisan", "query": "installment_amount"})
    assert not verify_reply_grounded("हर किस्त में 3 रुपया मिलै है।", res_pmk)[0]
    assert not verify_reply_grounded("सालाना सहायता 2000 रुपया मिलै है।", res_pmk)[0]

    # Claude M5/M6 + Codex m5/M8: weather range 9-24, swapped temps, clause-local rain+humidity, tomorrow == next_3_days[0]
    res_w = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "today"})
    assert verify_reply_grounded("जोधपुर में तापमान 9-24 डिग्री रहसी।", res_w)[0]
    assert verify_reply_grounded("जोधपुर में बारिश 15 प्रतिशत अर नमी 42 प्रतिशत रहसी।", res_w)[0]
    assert not verify_reply_grounded("जोधपुर में न्यूनतम 24 डिग्री अर अधिकतम 9 डिग्री रहसी।", res_w)[0]

    w_tom = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "tomorrow"})
    w_3d = execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "days": 3})
    assert w_tom["min_temp_c"] == w_3d["daily_forecast"][0]["min_temp_c"]
    assert w_tom["rain_prob_pct"] == w_3d["daily_forecast"][0]["rain_prob_pct"]
    assert execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "day": "yesterday"})["status"] == "not_found"

    # Codex M7 / Claude M5: bare "माफ करजो सा" or "कोनी" MUST NOT pass fabricated not_found claims
    res_w_nf = execute_tool_call({"intent": "weather_forecast", "district": "shimla"})
    assert not verify_reply_grounded("शिमला में आज बारिश कोनी आवसी।", res_w_nf)[0]
    res_m_nf = execute_tool_call({"intent": "mandi_price", "crop": "kiwi", "mandi": "nagaur"})
    assert not verify_reply_grounded("माफ करजो सा, आज भाव खूब तेज चाल रह्यो है।", res_m_nf)[0]
    assert verify_reply_grounded("म्हारे पास इण मंडी रो भाव दर्ज नीं है।", res_m_nf)[0]

    # Codex M9 / m8: string float "3.0" rejected cleanly; invalid/duplicate/contradictory clarify.missing rejected
    assert execute_tool_call({"intent": "weather_forecast", "district": "jodhpur", "days": "3.0"})["status"] == "invalid"
    assert execute_tool_call({"intent": "clarify", "missing": ["banana", "banana"]})["status"] == "invalid"
    assert execute_tool_call({"intent": "clarify", "crop": "jeera", "missing": ["crop"]})["status"] == "invalid"
