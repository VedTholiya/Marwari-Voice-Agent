"""
Deterministic Rajasthan Farmer Lookup Tools & Grounding Verifiers (Zero Black Boxes).

Governs the `<tool_call>` -> `<tool_result>` -> `<reply>` execution contract across:
- Phase P2 synthetic dialogue generation (`src/data/synth_farmer.py`)
- Phase P3b verifiable GRPO/DPO rewards (`src/slm/rewards.py`)
- Phase P4 3-layer evaluation (`src/evals/run_eval_suite.py`)
- Live Marwari Voice Agent MVP (`src/demo/`)

All numbers (mandi prices, MSP, weather temperatures/probabilities, scheme subsidies,
and agronomy dosages) come exclusively from deterministic snapshot tables here so
`verify_reply_grounded()` can detect hallucinated figures, spelled-out number bypasses,
unit/field swaps, and fabricated `not_found` answers with zero ambiguity.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SNAPSHOT_DATE = "2026-12-25"

ACTION_INTENTS = frozenset({"mandi_price", "weather_forecast", "govt_scheme", "crop_advisory"})
NON_ACTION_INTENTS = frozenset({"clarify", "out_of_scope"})
ALL_INTENTS = ACTION_INTENTS | NON_ACTION_INTENTS

FORBIDDEN_WRAPPER_KEYS = frozenset({"name", "arguments", "slots", "parameters", "tool", "function"})

ALLOWED_SLOTS_BY_INTENT: Dict[str, frozenset[str]] = {
    "mandi_price": frozenset({
        "crop", "mandi", "day", "period", "price_type",
        "quantity_qtl", "quantity_bags", "season", "threshold", "threshold_kg",
    }),
    "weather_forecast": frozenset({
        "district", "mandi", "day", "days", "event", "crop", "metric", "threshold_c",
    }),
    "govt_scheme": frozenset({
        "scheme", "query", "amount", "amount_lakh", "cause", "crop", "hp", "land_ha", "season",
    }),
    "crop_advisory": frozenset({
        "crop", "issue", "crop_age_days",
    }),
    "clarify": frozenset({
        "missing", "crop", "mandi", "district", "scheme", "issue",
    }),
    "out_of_scope": frozenset({
        "reason",
    }),
}

VALID_CLARIFY_MISSING_SLOTS = frozenset({"crop", "mandi", "district", "scheme", "issue", "day", "quantity_qtl"})

# ---- Canonical Alias Tables (Devanagari / Marwari / Hindi / English -> Canonical ID) ----

MANDI_ALIASES: Dict[str, str] = {
    "nagaur": "nagaur", "नागौर": "nagaur", "नागोर": "nagaur",
    "merta": "merta", "merta_city": "merta", "मेड़ता": "merta", "मेरता": "merta", "मेडता": "merta",
    "jodhpur": "jodhpur", "जोधपुर": "jodhpur", "जोदपुर": "jodhpur",
    "bikaner": "bikaner", "बीकानेर": "bikaner", "बिकानेर": "bikaner",
    "nokha": "nokha", "नोखा": "nokha",
    "pali": "pali", "पाली": "pali",
    "barmer": "barmer", "बाड़मेर": "barmer", "बाडमेर": "barmer",
    "sojat": "sojat", "सोजत": "sojat",
    "sri_ganganagar": "sri_ganganagar", "sriganganagar": "sri_ganganagar", "ganganagar": "sri_ganganagar",
    "श्रीगंगानगर": "sri_ganganagar", "गंगानगर": "sri_ganganagar",
    "phalodi": "phalodi", "फलोदी": "phalodi",
    "jalore": "jalore", "jalor": "jalore", "जालोर": "jalore", "जालौर": "jalore",
    "jaisalmer": "jaisalmer", "जैसलमेर": "jaisalmer",
    "ajmer": "ajmer", "अजमेर": "ajmer",
    "kota": "kota", "कोटा": "kota",
    "sikar": "sikar", "सीकर": "sikar",
    "churu": "churu", "चूरू": "churu", "चुरू": "churu",
    "hanumangarh": "hanumangarh", "हनुमानगढ़": "hanumangarh", "हनुमानगढ": "hanumangarh",
    "sumerpur": "sumerpur", "सुमेरपुर": "sumerpur",
    "sirohi": "sirohi", "सिरोही": "sirohi",
    # Extra Rajasthan mandis/districts for P2 training generalization beyond Gold 100
    "alwar": "alwar", "अलवर": "alwar",
    "jaipur": "jaipur", "जयपुर": "jaipur",
    "bhilwara": "bhilwara", "भीलवाड़ा": "bhilwara",
    "tonk": "tonk", "टोंक": "tonk",
    "jhunjhunu": "jhunjhunu", "झुंझुनूं": "jhunjhunu", "झुंझुनू": "jhunjhunu",
    "bharatpur": "bharatpur", "भरतपुर": "bharatpur",
    "bundi": "bundi", "बूंदी": "bundi",
    "baran": "baran", "बारां": "baran",
    "jhalawar": "jhalawar", "झालावाड़": "jhalawar",
    "dausa": "dausa", "दौसा": "dausa",
    "chittorgarh": "chittorgarh", "चित्तौड़गढ़": "chittorgarh",
    "didwana": "didwana", "डीडवाना": "didwana",
    "kuchaman": "kuchaman", "कुचामन": "kuchaman",
    "balotra": "balotra", "बालोतरा": "balotra",
    "osian": "osian", "ओसियां": "osian",
}

CROP_ALIASES: Dict[str, str] = {
    "jeera": "jeera", "cumin": "jeera", "जीरा": "jeera", "जीरो": "jeera", "जीरे": "jeera",
    "isabgol": "isabgol", "psyllium": "isabgol", "ईसबगोल": "isabgol", "इसबगोल": "isabgol",
    "bajra": "bajra", "bajri": "bajra", "pearl_millet": "bajra", "बाजरी": "bajra", "बाजरा": "bajra", "बाजरे": "bajra",
    "guar": "guar", "guar_gum": "guar", "ग्वार": "guar", "गवार": "guar",
    "moth": "moth", "moth_bean": "moth", "मोठ": "moth",
    "moong": "moong", "mung": "moong", "मूंग": "moong",
    "sarson": "sarson", "mustard": "sarson", "सरसों": "sarson", "सरसो": "sarson",
    "mehndi": "mehndi", "henna": "mehndi", "मेहंदी": "mehndi",
    "wheat": "wheat", "गेहूं": "wheat", "गेहूँ": "wheat", "गेहू": "wheat",
    "cotton": "cotton", "narma": "cotton", "कपास": "cotton", "नरमा": "cotton",
    "groundnut": "groundnut", "peanut": "groundnut", "मूंगफली": "groundnut",
    "chana": "chana", "gram": "chana", "चणा": "chana", "चना": "chana", "चणे": "chana",
    "saunf": "saunf", "fennel": "saunf", "सौंप": "saunf", "सौंफ": "saunf",
    "barley": "barley", "jau": "barley", "जौ": "barley",
    "soybean": "soybean", "सोयाबीन": "soybean",
    "coriander": "coriander", "dhaniya": "coriander", "धनिया": "coriander",
    "onion": "onion", "pyaj": "onion", "प्याज": "onion", "कांदा": "onion",
    "paddy": "paddy", "dhan": "paddy", "धान": "paddy",
    "watermelon": "watermelon", "matira": "watermelon", "मतीरा": "watermelon",
    "castor": "castor", "arandi": "castor", "अरंडी": "castor",
    "pomegranate": "pomegranate", "anar": "pomegranate", "अनार": "pomegranate",
    # Extra Rajasthan crops for P2 training diversity
    "til": "til", "sesame": "til", "तिल": "til",
    "taramira": "taramira", "तारामीरा": "taramira",
    "methi": "methi", "fenugreek": "methi", "मेथी": "methi",
    "garlic": "garlic", "lahsun": "garlic", "लहसुन": "garlic",
    "jowar": "jowar", "ज्वार": "jowar",
    "maize": "maize", "makka": "maize", "मक्का": "maize",
}

SCHEME_ALIASES: Dict[str, str] = {
    "pm_kisan": "pm_kisan", "pmkisan": "pm_kisan", "पीएम-किसान": "pm_kisan", "पीएम किसान": "pm_kisan",
    "pmfby": "pmfby", "fasal_bima": "pmfby", "फसल बीमा": "pmfby",
    "tarbandi": "tarbandi", "तारबंदी": "tarbandi",
    "pm_kusum": "pm_kusum", "kusum": "pm_kusum", "कुसुम": "pm_kusum",
    "kcc": "kcc", "kisan_credit_card": "kcc", "किसान क्रेडिट कार्ड": "kcc", "केसीसी": "kcc",
    "diggi_subsidy": "diggi_subsidy", "diggi": "diggi_subsidy", "डिग्गी": "diggi_subsidy",
    "micro_irrigation": "micro_irrigation", "sprinkler": "micro_irrigation", "फव्वारा": "micro_irrigation", "ड्रिप": "micro_irrigation",
    "cm_kisan_raj": "cm_kisan_raj", "cm_kisan": "cm_kisan_raj", "मुख्यमंत्री किसान सम्मान निधि": "cm_kisan_raj",
    "soil_health_card": "soil_health_card", "मृदा स्वास्थ्य कार्ड": "soil_health_card",
    "raj_kisan_sathi": "raj_kisan_sathi", "राज किसान साथी": "raj_kisan_sathi",
    "pashudhan_bima": "pashudhan_bima", "पशुधन बीमा": "pashudhan_bima",
    "farm_pond": "farm_pond", "फार्म पौंड": "farm_pond", "खेत तलाई": "farm_pond",
    "gopal_credit_card": "gopal_credit_card", "गोपाल क्रेडिट कार्ड": "gopal_credit_card",
    # Extra schemes for P2 diversity
    "pkvy": "pkvy", "paramparagat_krishi": "pkvy", "परंपरागत कृषि विकास": "pkvy",
    "kisan_kalyan_kosh": "kisan_kalyan_kosh", "कृषक कल्याण कोष": "kisan_kalyan_kosh",
    "polyhouse_subsidy": "polyhouse_subsidy", "पॉलीहाउस": "polyhouse_subsidy",
}

ADVISORY_ISSUE_ALIASES: Dict[str, str] = {
    "blight": "blight", "charma": "blight", "झुलसा": "blight", "चरमा": "blight",
    "aphids": "aphids", "chepa": "aphids", "चेपा": "aphids", "माहू": "aphids",
    "sowing_seed_rate": "sowing_seed_rate", "seed_rate": "sowing_seed_rate", "बुवाई": "sowing_seed_rate",
    "wilt": "wilt", "uktha": "wilt", "उकठा": "wilt",
    "first_irrigation": "first_irrigation", "पहली सिंचाई": "first_irrigation",
    "termites": "termites", "deemak": "termites", "दीमक": "termites",
    "frost_protection": "frost_protection", "frost": "frost_protection", "पाला": "frost_protection", "पाळो": "frost_protection",
    "downy_mildew": "downy_mildew", "जोगिया": "downy_mildew",
    "fertilizer": "fertilizer", "खाद": "fertilizer", "उर्वरक": "fertilizer",
    "yellow_mosaic": "yellow_mosaic", "पीला मोजेक": "yellow_mosaic",
    "variety": "variety", "किस्म": "variety",
    "harvest_timing": "harvest_timing", "कटाई": "harvest_timing",
    "drip_irrigation": "drip_irrigation", "ड्रिप": "drip_irrigation",
    "pink_bollworm": "pink_bollworm", "गुलाबी सुंडी": "pink_bollworm",
    "weeds": "weeds", "खरपतवार": "weeds",
}

# ---- Deterministic Rajasthan Agri Snapshot Tables (INR / quintal, unless noted) ----
# Note: Mock benchmark reference table (not a live mandi API). Keep numeric grounding strictly
# anchored to this table during offline SFT/GRPO/eval; replace with live AGMARKNET/IMD APIs for prod.

BASE_CROP_PRICES: Dict[str, Dict[str, Any]] = {
    "jeera": {"modal": 24500, "min": 23200, "max": 25800, "msp": None, "trend": "up", "delta": 450, "arrival_qtl": 4200},
    "isabgol": {"modal": 14200, "min": 13400, "max": 15100, "msp": None, "trend": "stable", "delta": 100, "arrival_qtl": 2800},
    "bajra": {"modal": 2480, "min": 2350, "max": 2620, "msp": 2625, "trend": "up", "delta": 40, "arrival_qtl": 6100},
    "guar": {"modal": 5350, "min": 5100, "max": 5600, "msp": None, "trend": "down", "delta": -120, "arrival_qtl": 5400},
    "moth": {"modal": 6400, "min": 6100, "max": 6750, "msp": None, "trend": "stable", "delta": 50, "arrival_qtl": 1900},
    "moong": {"modal": 8150, "min": 7800, "max": 8550, "msp": 8682, "trend": "up", "delta": 180, "arrival_qtl": 3300},
    "sarson": {"modal": 5850, "min": 5550, "max": 6150, "msp": 5950, "trend": "up", "delta": 110, "arrival_qtl": 7200},
    "mehndi": {"modal": 7900, "min": 7400, "max": 8450, "msp": None, "trend": "up", "delta": 200, "arrival_qtl": 1400},
    "wheat": {"modal": 2620, "min": 2480, "max": 2780, "msp": 2425, "trend": "stable", "delta": 30, "arrival_qtl": 9500},
    "cotton": {"modal": 7350, "min": 7050, "max": 7680, "msp": 7521, "trend": "down", "delta": -90, "arrival_qtl": 4800},
    "groundnut": {"modal": 6300, "min": 5950, "max": 6650, "msp": 6783, "trend": "up", "delta": 140, "arrival_qtl": 5100},
    "chana": {"modal": 6100, "min": 5850, "max": 6420, "msp": 5650, "trend": "up", "delta": 150, "arrival_qtl": 4400},
    "saunf": {"modal": 11600, "min": 10900, "max": 12400, "msp": None, "trend": "stable", "delta": 80, "arrival_qtl": 1650},
    "barley": {"modal": 2180, "min": 2050, "max": 2320, "msp": 1980, "trend": "up", "delta": 60, "arrival_qtl": 3100},
    "soybean": {"modal": 4650, "min": 4400, "max": 4920, "msp": 4892, "trend": "down", "delta": -70, "arrival_qtl": 6200},
    "coriander": {"modal": 7450, "min": 7100, "max": 7850, "msp": None, "trend": "up", "delta": 160, "arrival_qtl": 2900},
    "onion": {"modal": 2700, "min": 2300, "max": 3100, "msp": None, "trend": "up", "delta": 200, "arrival_qtl": 3800, "modal_per_kg": 27},
    "paddy": {"modal": 3150, "min": 2950, "max": 3400, "msp": 2300, "trend": "stable", "delta": 40, "arrival_qtl": 5700},
    "watermelon": {"modal": 1450, "min": 1200, "max": 1700, "msp": None, "trend": "stable", "delta": 20, "arrival_qtl": 1100},
    "castor": {"modal": 6050, "min": 5800, "max": 6300, "msp": None, "trend": "up", "delta": 90, "arrival_qtl": 2400},
    "til": {"modal": 12400, "min": 11800, "max": 13100, "msp": 9267, "trend": "up", "delta": 220, "arrival_qtl": 1250},
    "taramira": {"modal": 5150, "min": 4900, "max": 5400, "msp": None, "trend": "stable", "delta": 30, "arrival_qtl": 980},
    "methi": {"modal": 6250, "min": 5950, "max": 6600, "msp": None, "trend": "up", "delta": 120, "arrival_qtl": 1320},
    "garlic": {"modal": 9800, "min": 8900, "max": 10800, "msp": None, "trend": "down", "delta": -250, "arrival_qtl": 1750},
    "jowar": {"modal": 3350, "min": 3150, "max": 3550, "msp": 3371, "trend": "stable", "delta": 25, "arrival_qtl": 1600},
    "maize": {"modal": 2320, "min": 2180, "max": 2460, "msp": 2225, "trend": "up", "delta": 45, "arrival_qtl": 2750},
    "pomegranate": {"modal": 7600, "min": 6800, "max": 8500, "msp": None, "trend": "up", "delta": 150, "arrival_qtl": 850},
}

# Strictly distinct per-mandi offsets (INR/qtl) so every cross-mandi comparison yields distinct prices
MANDI_OFFSETS: Dict[str, int] = {
    "nagaur": 0, "merta": 250, "jodhpur": 150, "bikaner": -100, "nokha": -50,
    "pali": 80, "barmer": -180, "sojat": 120, "sri_ganganagar": 100, "phalodi": -80,
    "jalore": -60, "jaisalmer": -220, "ajmer": 70, "kota": 140, "sikar": 60,
    "churu": -90, "hanumangarh": 90, "sumerpur": 110, "sirohi": -40,
    "alwar": 130, "jaipur": 200, "bhilwara": 40, "tonk": 20, "jhunjhunu": -30,
    "bharatpur": 115, "bundi": 95, "baran": 85, "jhalawar": 75, "dausa": 55,
    "chittorgarh": 65, "didwana": -20, "kuchaman": 30, "balotra": -140, "osian": 50,
}

WEATHER_TABLE: Dict[str, Dict[str, Any]] = {
    "jodhpur": {"min_temp_c": 9, "max_temp_c": 24, "rain_prob_pct": 15, "wind_kmph": 14, "humidity_pct": 42, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "low", "fog_risk": "low", "imd_alert": "none", "sky": "partly_cloudy"},
    "nagaur": {"min_temp_c": 7, "max_temp_c": 23, "rain_prob_pct": 20, "wind_kmph": 16, "humidity_pct": 45, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "low", "fog_risk": "moderate", "imd_alert": "none", "sky": "partly_cloudy"},
    "bikaner": {"min_temp_c": 6, "max_temp_c": 22, "rain_prob_pct": 25, "wind_kmph": 22, "humidity_pct": 40, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "moderate", "fog_risk": "moderate", "imd_alert": "yellow_wind", "sky": "windy_cloudy"},
    "barmer": {"min_temp_c": 10, "max_temp_c": 26, "rain_prob_pct": 10, "wind_kmph": 18, "humidity_pct": 35, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "moderate", "fog_risk": "none", "imd_alert": "none", "sky": "clear"},
    "jaisalmer": {"min_temp_c": 8, "max_temp_c": 25, "rain_prob_pct": 5, "wind_kmph": 20, "humidity_pct": 32, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "moderate", "fog_risk": "none", "imd_alert": "none", "sky": "clear"},
    "pali": {"min_temp_c": 9, "max_temp_c": 25, "rain_prob_pct": 10, "wind_kmph": 12, "humidity_pct": 44, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "low", "fog_risk": "low", "imd_alert": "none", "sky": "clear"},
    "sikar": {"min_temp_c": 4, "max_temp_c": 20, "rain_prob_pct": 35, "wind_kmph": 15, "humidity_pct": 55, "frost_risk": "high", "heatwave_risk": "none", "hail_risk": "moderate", "dust_storm_risk": "low", "fog_risk": "high", "imd_alert": "yellow_cold_wave", "sky": "cloudy"},
    "churu": {"min_temp_c": 3, "max_temp_c": 19, "rain_prob_pct": 20, "wind_kmph": 16, "humidity_pct": 52, "frost_risk": "high", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "low", "fog_risk": "high", "imd_alert": "yellow_cold_wave", "sky": "foggy"},
    "jalore": {"min_temp_c": 10, "max_temp_c": 26, "rain_prob_pct": 10, "wind_kmph": 11, "humidity_pct": 38, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "low", "fog_risk": "none", "imd_alert": "none", "sky": "clear"},
    "phalodi": {"min_temp_c": 8, "max_temp_c": 24, "rain_prob_pct": 10, "wind_kmph": 24, "humidity_pct": 34, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "moderate", "fog_risk": "none", "imd_alert": "none", "sky": "windy"},
    "sri_ganganagar": {"min_temp_c": 4, "max_temp_c": 18, "rain_prob_pct": 30, "wind_kmph": 12, "humidity_pct": 68, "frost_risk": "high", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "none", "fog_risk": "high", "imd_alert": "yellow_fog", "sky": "dense_fog"},
    "merta": {"min_temp_c": 7, "max_temp_c": 23, "rain_prob_pct": 25, "wind_kmph": 14, "humidity_pct": 46, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "low", "fog_risk": "low", "imd_alert": "none", "sky": "partly_cloudy"},
    "ajmer": {"min_temp_c": 8, "max_temp_c": 23, "rain_prob_pct": 20, "wind_kmph": 13, "humidity_pct": 48, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "none", "fog_risk": "low", "imd_alert": "none", "sky": "partly_cloudy"},
    "kota": {"min_temp_c": 9, "max_temp_c": 24, "rain_prob_pct": 15, "wind_kmph": 10, "humidity_pct": 54, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "moderate", "imd_alert": "none", "sky": "clear"},
    "hanumangarh": {"min_temp_c": 3, "max_temp_c": 18, "rain_prob_pct": 25, "wind_kmph": 14, "humidity_pct": 65, "frost_risk": "high", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "none", "fog_risk": "high", "imd_alert": "yellow_cold_wave", "sky": "dense_fog"},
    "sirohi": {"min_temp_c": 8, "max_temp_c": 24, "rain_prob_pct": 10, "wind_kmph": 10, "humidity_pct": 42, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "low", "imd_alert": "none", "sky": "clear"},
    "nokha": {"min_temp_c": 6, "max_temp_c": 22, "rain_prob_pct": 15, "wind_kmph": 21, "humidity_pct": 39, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "moderate", "fog_risk": "low", "imd_alert": "none", "sky": "windy"},
    "alwar": {"min_temp_c": 5, "max_temp_c": 20, "rain_prob_pct": 30, "wind_kmph": 12, "humidity_pct": 60, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "none", "fog_risk": "high", "imd_alert": "yellow_fog", "sky": "foggy"},
    "jaipur": {"min_temp_c": 7, "max_temp_c": 22, "rain_prob_pct": 20, "wind_kmph": 13, "humidity_pct": 50, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "moderate", "imd_alert": "none", "sky": "partly_cloudy"},
    "bhilwara": {"min_temp_c": 8, "max_temp_c": 23, "rain_prob_pct": 15, "wind_kmph": 11, "humidity_pct": 47, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "low", "imd_alert": "none", "sky": "clear"},
    "tonk": {"min_temp_c": 7, "max_temp_c": 22, "rain_prob_pct": 20, "wind_kmph": 12, "humidity_pct": 51, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "moderate", "imd_alert": "none", "sky": "partly_cloudy"},
    "jhunjhunu": {"min_temp_c": 4, "max_temp_c": 20, "rain_prob_pct": 25, "wind_kmph": 15, "humidity_pct": 54, "frost_risk": "high", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "low", "fog_risk": "high", "imd_alert": "yellow_cold_wave", "sky": "foggy"},
    "bharatpur": {"min_temp_c": 6, "max_temp_c": 20, "rain_prob_pct": 25, "wind_kmph": 11, "humidity_pct": 62, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "high", "imd_alert": "yellow_fog", "sky": "foggy"},
    "bundi": {"min_temp_c": 9, "max_temp_c": 24, "rain_prob_pct": 15, "wind_kmph": 10, "humidity_pct": 52, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "low", "imd_alert": "none", "sky": "clear"},
    "baran": {"min_temp_c": 9, "max_temp_c": 24, "rain_prob_pct": 15, "wind_kmph": 10, "humidity_pct": 53, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "low", "imd_alert": "none", "sky": "clear"},
    "jhalawar": {"min_temp_c": 10, "max_temp_c": 25, "rain_prob_pct": 10, "wind_kmph": 9, "humidity_pct": 50, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "low", "imd_alert": "none", "sky": "clear"},
    "dausa": {"min_temp_c": 6, "max_temp_c": 21, "rain_prob_pct": 20, "wind_kmph": 12, "humidity_pct": 53, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "moderate", "imd_alert": "none", "sky": "partly_cloudy"},
    "chittorgarh": {"min_temp_c": 8, "max_temp_c": 24, "rain_prob_pct": 10, "wind_kmph": 11, "humidity_pct": 46, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "none", "fog_risk": "low", "imd_alert": "none", "sky": "clear"},
    "didwana": {"min_temp_c": 6, "max_temp_c": 22, "rain_prob_pct": 20, "wind_kmph": 15, "humidity_pct": 46, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "low", "fog_risk": "moderate", "imd_alert": "none", "sky": "partly_cloudy"},
    "kuchaman": {"min_temp_c": 6, "max_temp_c": 22, "rain_prob_pct": 20, "wind_kmph": 14, "humidity_pct": 47, "frost_risk": "moderate", "heatwave_risk": "none", "hail_risk": "low", "dust_storm_risk": "low", "fog_risk": "moderate", "imd_alert": "none", "sky": "partly_cloudy"},
    "balotra": {"min_temp_c": 10, "max_temp_c": 26, "rain_prob_pct": 10, "wind_kmph": 17, "humidity_pct": 36, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "moderate", "fog_risk": "none", "imd_alert": "none", "sky": "clear"},
    "osian": {"min_temp_c": 8, "max_temp_c": 24, "rain_prob_pct": 15, "wind_kmph": 15, "humidity_pct": 40, "frost_risk": "low", "heatwave_risk": "none", "hail_risk": "none", "dust_storm_risk": "low", "fog_risk": "low", "imd_alert": "none", "sky": "partly_cloudy"},
}

SCHEME_TABLE: Dict[str, Dict[str, Any]] = {
    "pm_kisan": {
        "name": "PM-KISAN Samman Nidhi",
        "annual_benefit_inr": 6000,
        "installment_inr": 2000,
        "installments_per_year": 3,
        "ekyc_mandatory": True,
        "ekyc_channels": "pmkisan.gov.in OTP or nearest e-Mitra/CSC",
        "aadhaar_seeding": "Link Aadhaar with bank account (NPCI DBT enabled) at bank branch",
        "land_verification": "Verify jamabandi/khasra at Patwari or Tehsil office for state portal approval",
        "status_check": "Check Beneficiary Status on pmkisan.gov.in using registration number and OTP or at e-Mitra",
        "helpline": "155261",
    },
    "pmfby": {
        "name": "Pradhan Mantri Fasal Bima Yojana",
        "rabi_premium_pct": 1.5,
        "kharif_premium_pct": 2.0,
        "commercial_premium_pct": 5.0,
        "claim_deadline_hours": 72,
        "helpline": "14447",
        "claim_process": "Report crop damage within 72 hours via Krishi Rakshak helpline 14447, Crop Insurance app, or bank branch",
    },
    "tarbandi": {
        "name": "Rajasthan Tarbandi Yojana",
        "min_land_ha": 1.5,
        "subsidy_small_marginal_pct": 60,
        "max_subsidy_small_marginal_inr": 48000,
        "subsidy_general_pct": 50,
        "max_subsidy_general_inr": 40000,
        "max_length_m": 400,
        "apply": "Apply online on Raj Kisan Sathi portal or e-Mitra with Jan Aadhaar and latest jamabandi",
    },
    "pm_kusum": {
        "name": "PM-KUSUM Solar Pump Yojana",
        "subsidy_pct": 60,
        "farmer_share_pct": 40,
        "supported_hp": "3, 5, 7.5 HP",
        "documents": "Jan Aadhaar, latest jamabandi (within 6 months), water source proof, bank passbook, passport photo",
        "apply": "Apply on Raj Kisan Sathi portal or e-Mitra",
    },
    "kcc": {
        "name": "Kisan Credit Card",
        "base_interest_pct": 7.0,
        "prompt_repayment_subvention_pct": 3.0,
        "effective_interest_pct": 4.0,
        "subvention_limit_lakh": 3,
        "subvention_limit_inr": 300000,
        "apply": "Apply at nearest commercial, rural, or cooperative bank with Aadhaar, jamabandi, and photo",
    },
    "diggi_subsidy": {
        "name": "Rajasthan Diggi Anudan Yojana",
        "subsidy_small_marginal_pct": 85,
        "max_subsidy_small_marginal_inr": 340000,
        "subsidy_general_pct": 75,
        "max_subsidy_general_inr": 300000,
        "min_land_ha": 0.5,
        "apply": "Apply on Raj Kisan Sathi portal with Jan Aadhaar, jamabandi, and irrigation proof",
    },
    "micro_irrigation": {
        "name": "Rajasthan Sprinkler / Drip Micro-Irrigation Subsidy",
        "subsidy_small_marginal_pct": 75,
        "subsidy_general_pct": 70,
        "apply": "Apply on Raj Kisan Sathi portal or nearest e-Mitra with Jan Aadhaar, jamabandi, and water source proof",
    },
    "cm_kisan_raj": {
        "name": "Rajasthan Mukhyamantri Kisan Samman Nidhi",
        "extra_annual_benefit_inr": 3000,
        "combined_with_pm_kisan_inr": 9000,
        "eligibility": "Registered PM-KISAN beneficiary farmers in Rajasthan",
    },
    "soil_health_card": {
        "name": "Soil Health Card Scheme",
        "testing_fee_inr": 0,
        "where": "Free soil testing at nearest Krishi Vigyan Kendra (KVK), district soil testing lab, or agriculture supervisor",
    },
    "raj_kisan_sathi": {
        "name": "Raj Kisan Sathi Portal",
        "machinery_subsidy_pct": 50,
        "portal": "rajkisan.rajasthan.gov.in",
        "apply": "Forms open seasonally per district targets on Raj Kisan Sathi portal or e-Mitra using Jan Aadhaar",
    },
    "pashudhan_bima": {
        "name": "Mukhyamantri Mangala Pashu Bima / Livestock Insurance",
        "subsidy_sc_st_bpl_pct": 70,
        "subsidy_general_pct": 50,
        "apply": "Register cattle with ear-tag health certificate via nearest veterinary hospital or e-Mitra",
    },
    "farm_pond": {
        "name": "Rajasthan Farm Pond (Khet Talai) Subsidy",
        "min_land_ha": 0.3,
        "subsidy_small_marginal_pct": 70,
        "max_subsidy_plastic_lined_inr": 135000,
        "apply": "Apply on Raj Kisan Sathi portal or e-Mitra with Jan Aadhaar and jamabandi",
    },
    "gopal_credit_card": {
        "name": "Rajasthan Gopal Credit Card Yojana",
        "loan_limit_inr": 100000,
        "interest_pct": 0,
        "eligibility": "Dairy farmers associated with registered milk cooperative societies in Rajasthan",
    },
    "pkvy": {
        "name": "Paramparagat Krishi Vikas Yojana (Organic Farming)",
        "assistance_per_ha_inr": 31500,
        "duration_years": 3,
        "apply": "Join a 20-hectare farmer cluster through the block agriculture officer",
    },
    "kisan_kalyan_kosh": {
        "name": "Rajasthan Krishak Kalyan Kosh",
        "support": "Interest subvention, mandi infrastructure, and emergency crop relief via Rajasthan Agriculture Department",
    },
    "polyhouse_subsidy": {
        "name": "Rajasthan Polyhouse / Green House Subsidy",
        "subsidy_small_marginal_pct": 70,
        "subsidy_general_pct": 50,
        "apply": "Apply on Raj Kisan Sathi portal with Jan Aadhaar, jamabandi, and soil-water test report",
    },
}

ADVISORY_TABLE: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("jeera", "blight"): {"remedy": "Mancozeb 75% WP spray", "dosage": "2 g per liter water", "timing": "Spray in evening and repeat after 10 to 12 days if needed", "precaution": "Avoid excess irrigation and morning dew spraying"},
    ("sarson", "aphids"): {"remedy": "Imidacloprid 17.8% SL or Thiamethoxam 25% WG", "dosage": "0.5 ml per liter water", "timing": "Spray late evening to protect honeybees", "precaution": "Install yellow sticky traps first when infestation starts"},
    ("jeera", "sowing_seed_rate"): {"best_window": "1 to 25 November", "seed_rate_kg_per_ha": 12, "row_spacing_cm": 30, "precaution": "Treat seed with Carbendazim 2 g per kg before sowing"},
    ("isabgol", "wilt"): {"remedy": "Seed treatment with Trichoderma viride or Carbendazim drench", "dosage": "2 g Carbendazim per liter water", "timing": "Apply at root zone at early wilting", "precaution": "Avoid waterlogging and follow crop rotation"},
    ("wheat", "first_irrigation"): {"days_after_sowing": 21, "stage": "CRI (Crown Root Initiation)", "precaution": "Delaying beyond 25 days reduces tillering and yield"},
    ("chana", "termites"): {"remedy": "Chlorpyrifos 20% EC soil drench or seed treatment", "dosage": "4 ml per liter water with irrigation", "timing": "Apply with light irrigation at early attack", "precaution": "Use well-decomposed FYM; raw dung attracts termites"},
    ("jeera", "frost_protection"): {"remedy": "0.1% Sulphuric acid or wettable sulphur spray plus light evening irrigation", "dosage": "1 ml commercial sulphuric acid per liter water (or 2 g wettable sulphur)", "timing": "Spray before forecasted frost night and create light smoke on north-west border", "precaution": "Always add acid slowly to water, never water to acid"},
    ("sarson", "frost_protection"): {"remedy": "0.1% Sulphuric acid or wettable sulphur spray plus light evening irrigation", "dosage": "1 ml per liter water (or 2 g wettable sulphur)", "timing": "Apply before frost evening", "precaution": "Light irrigation keeps soil temperature 1 to 2 degrees warmer"},
    ("bajra", "downy_mildew"): {"remedy": "Uproot infected plants and spray Metalaxyl 35% WS / Ridomil", "dosage": "2 g per liter water", "timing": "Spray at 20 to 25 days after sowing if yellow streaks appear", "precaution": "Use resistant hybrids like HHB-67 Improved"},
    ("jeera", "fertilizer"): {"urea_kg_per_ha": 65, "dap_kg_per_ha": 45, "timing": "Give full DAP at sowing and split Urea at 30 days after sowing", "precaution": "Excess nitrogen increases blight risk"},
    ("moong", "yellow_mosaic"): {"remedy": "Control whitefly vector with Imidacloprid 17.8% SL", "dosage": "0.5 ml per liter water", "timing": "Uproot yellow plants first, then spray in evening", "precaution": "Use resistant varieties like IPM-02-3 or GM-4"},
    ("guar", "variety"): {"recommended_varieties": "RGC-936, RGC-1003, RGC-1066", "maturity_days": 85, "precaution": "RGC-936 performs well under low rainfall in western Rajasthan"},
    ("sarson", "harvest_timing"): {"indicator": "Harvest when 75% to 80% siliquae (pods) turn yellow", "timing": "Harvest in early morning to prevent grain shattering", "precaution": "Avoid midday harvesting on dry pods"},
    ("pomegranate", "drip_irrigation"): {"water_saving_pct": 50, "yield_gain_pct": 25, "precaution": "Flush drip laterals every 15 days to prevent salt clogging"},
    ("jeera", "drip_irrigation"): {"water_saving_pct": 45, "yield_gain_pct": 20, "precaution": "Drip reduces humidity and lowers blight incidence"},
    ("cotton", "pink_bollworm"): {"remedy": "Install pheromone traps (5 per acre) and spray Emamectin benzoate 5% SG", "dosage": "0.4 g per liter water", "timing": "Spray when trap catch exceeds 8 moths per night", "precaution": "Destroy leftover stalks after last picking"},
    ("jeera", "weeds"): {"remedy": "One light hand weeding at 20 to 25 days after sowing", "pre_emergence_option": "Pendimethalin 30% EC within 2 days of sowing at 3.3 L per ha", "timing": "At 20 days prefer manual weeding to avoid crop stress"},
    ("wheat", "fertilizer"): {"urea_kg_per_ha": 130, "dap_kg_per_ha": 100, "timing": "Full DAP at sowing, Urea split at first and second irrigation"},
    ("chana", "wilt"): {"remedy": "Seed treatment with Trichoderma viride 8 g per kg seed", "dosage": "8 g per kg seed", "timing": "Treat before sowing and avoid sowing before mid-October"},
    ("groundnut", "termites"): {"remedy": "Chlorpyrifos 20% EC drench with irrigation", "dosage": "4 ml per liter water", "timing": "Apply at pegging stage if wilting appears"},
    ("bajra", "sowing_seed_rate"): {"best_window": "Late June to mid July with onset of monsoon", "seed_rate_kg_per_ha": 4, "row_spacing_cm": 45},
}

# ---- Strict Numeric Grammar & Spelled-Number Detectors ----

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Valid unsigned numbers: plain digits, Indian/Western comma-grouped integers, optional decimals.
# Negative sign is captured ONLY when preceded by start/whitespace/open-paren (never eating "10-12").
_SIGNED_NUM_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[=:{]))-\d+(?:,\d{2,3})*(?:\.\d+)?|\d+(?:,\d{2,3})*(?:\.\d+)?"
)
_LEADING_DOT_DEC_RE = re.compile(r"(?<!\d)\.\d+")
_BAD_COMMA_GROUP_RE = re.compile(r"\d+(?:,\d+)+")
_VALID_INT_GROUP_RE = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})$")

# Unambiguous Hindi/Marwari/English magnitude & cardinal words that must NEVER bypass digit grounding
_UNAMBIGUOUS_NUMBER_WORDS: frozenset[str] = frozenset({
    # Magnitudes & fractions
    "सौ", "हजार", "हज़ार", "लाख", "करोड़", "करोड", "अरब",
    "डेढ़", "ढाई", "साढ़े", "सवा", "पौने", "आधा", "आधी", "तिगुना", "दुगुना",
    # Hindi / Marwari cardinals 10-99 (unambiguous number words)
    "शून्य", "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
    # English magnitudes / cardinals
    "hundred", "thousand", "lakh", "lakhs", "crore", "crores",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
})

# Small cardinals (1..9) that can also appear in idioms or verbs ("दो" = give, "एक" = a/one):
# reject these ONLY when paired with a unit/measure/currency word (e.g., "दो ग्राम", "पांच दिन").
_SMALL_CARDINAL_WORDS = (
    "एक", "दो", "तीन", "चार", "पांच", "पाँच", "छह", "छ", "सात", "आठ", "नौ",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
)
_MEASURE_UNIT_WORDS = (
    "रुपया", "रुपये", "रुपए", "रुपियां", "रुपियाँ", "क्विंटल", "किलो", "किग्रा", "ग्राम", "मिली", "एमएल", "लीटर",
    "डिग्री", "परसेंट", "प्रतिशत", "फीसदी", "घंटा", "घंटे", "दिन", "साल", "महीना", "महीने",
    "हेक्टेयर", "एकड़", "बीघा", "मीटर", "किस्त", "हजार", "हज़ार", "सौ", "लाख", "करोड़",
    "rupee", "rupees", "quintal", "quintals", "kg", "gram", "grams", "percent", "degree", "degrees",
    "hour", "hours", "day", "days", "year", "years",
)
_SMALL_NUM_WITH_UNIT_RE = re.compile(
    r"(?:^|[\s,।?!()\-])("
    + "|".join(_SMALL_CARDINAL_WORDS)
    + r")\s+("
    + "|".join(_MEASURE_UNIT_WORDS)
    + r")(?=$|[\s,।?!()\-])",
    flags=re.IGNORECASE,
)
# Idiomatic unit-basis expressions ("एक लीटर पानी में 2 ग्राम", "एक किस्त में 2000") are NOT spelled prices
_ALLOWED_UNIT_BASIS_PHRASES = frozenset({
    "एक लीटर", "एक क्विंटल", "एक किलो", "एक किस्त", "एक हेक्टेयर", "एक एकड़", "एक बीघा", "एक दिन", "एक साल",
})

# Metadata keys whose numbers must NEVER authorize factual numbers in a reply
_METADATA_KEYS = frozenset({"date", "snapshot_date", "status", "intent", "day", "message", "error"})

_UNAVAILABILITY_MARKERS = tuple(
    unicodedata.normalize("NFC", m)
    for m in (
        "उपलब्ध कोनी", "उपलब्ध नहीं", "उपलब्ध नही", "उपलब्ध नीं",
        "जानकारी नहीं", "जानकारी नही", "जानकारी कोनी", "जानकारी नीं",
        "सूची में नहीं", "सूची में नही", "सूची में कोनी", "सूची में नीं",
        "अनुमान नहीं", "अनुमान नही", "अनुमान कोनी", "अनुमान नीं",
        "डेटा नहीं", "डेटा कोनी", "दर्ज नहीं", "दर्ज नीं", "दर्ज कोनी",
        "भाव नहीं है", "भाव कोनी है", "कृषि विज्ञान केंद्र", "unavailable", "not available",
    )
)

_DECREASE_MARKERS = tuple(
    unicodedata.normalize("NFC", m) for m in ("घट", "गिर", "नीचे", "कम हुयो", "कम हुआ", "मंदा", "टूटा")
)
_INCREASE_MARKERS = tuple(
    unicodedata.normalize("NFC", m) for m in ("बढ़", "तेज", "ऊपर", "चढ़", "उछाल")
)
_UNAMBIGUOUS_NUMBER_WORDS = frozenset(unicodedata.normalize("NFC", w) for w in _UNAMBIGUOUS_NUMBER_WORDS)


def normalize_slot_value(value: Any, alias_map: Dict[str, str]) -> str:
    """Normalize a single or comma-separated slot string using a canonical alias map."""
    raw = str(value).strip()
    if not raw:
        return ""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    out: List[str] = []
    for part in parts:
        key = part.lower().replace("-", "_").replace(" ", "_")
        out.append(alias_map.get(part, alias_map.get(part.lower(), alias_map.get(key, key))))
    return ",".join(out)


def validate_tool_call_schema(tool_call: Any) -> Tuple[bool, Optional[str]]:
    """
    Shared strict validator for the locked 6-intent flat JSON schema.
    Rejects wrapper keys (`name`, `arguments`, `slots`), unknown extra keys, nested dicts,
    invalid `quantity_qtl` (<=0, NaN, Inf, bool), invalid `days`, and empty `clarify.missing`.
    """
    if not isinstance(tool_call, dict):
        return False, "tool_call must be a JSON object"

    for bad_key in FORBIDDEN_WRAPPER_KEYS:
        if bad_key in tool_call:
            return False, f"forbidden nested wrapper key: {bad_key!r}"

    raw_intent = tool_call.get("intent")
    if not isinstance(raw_intent, str) or raw_intent.strip() not in ALL_INTENTS:
        return False, f"unknown intent: {raw_intent!r}"
    intent = raw_intent.strip()

    allowed = ALLOWED_SLOTS_BY_INTENT[intent] | {"intent"}
    extra_keys = sorted(set(tool_call.keys()) - allowed)
    if extra_keys:
        return False, f"unexpected slot keys for {intent}: {extra_keys}"

    for key, val in tool_call.items():
        if key == "intent":
            continue
        if intent == "clarify" and key == "missing":
            if not isinstance(val, list) or not val or not all(isinstance(x, str) and x.strip() for x in val):
                return False, "clarify.missing must be a non-empty list of strings"
            cleaned_missing = [x.strip() for x in val]
            if len(set(cleaned_missing)) != len(cleaned_missing):
                return False, f"clarify.missing contains duplicate slots: {cleaned_missing}"
            invalid_missing = [x for x in cleaned_missing if x not in VALID_CLARIFY_MISSING_SLOTS]
            if invalid_missing:
                return False, f"clarify.missing contains unknown slots: {invalid_missing}"
            provided = {k for k, v in tool_call.items() if k not in ("intent", "missing") and v is not None}
            contradictions = sorted(provided & set(cleaned_missing))
            if contradictions:
                return False, f"clarify.missing contradicts provided slots: {contradictions}"
            continue
        if isinstance(val, (dict, list, tuple, set)):
            return False, f"nested container not allowed in flat slot {key!r}"
        if val is not None and not isinstance(val, (str, int, float, bool)):
            return False, f"unsupported slot value type for {key!r}: {type(val).__name__}"

    if intent == "clarify" and "missing" not in tool_call:
        return False, "clarify requires non-empty 'missing' list"
    if intent == "out_of_scope":
        reason = tool_call.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return False, "out_of_scope requires non-empty string 'reason'"

    if "quantity_qtl" in tool_call and tool_call["quantity_qtl"] is not None:
        raw_q = tool_call["quantity_qtl"]
        if isinstance(raw_q, bool):
            return False, "quantity_qtl cannot be boolean"
        try:
            qty = float(raw_q)
        except (TypeError, ValueError):
            return False, f"invalid quantity_qtl: {raw_q!r}"
        if not math.isfinite(qty) or qty <= 0 or qty > 100000:
            return False, f"quantity_qtl must be finite and in (0, 100000], got {raw_q!r}"

    if "days" in tool_call and tool_call["days"] is not None:
        raw_d = tool_call["days"]
        if isinstance(raw_d, bool):
            return False, "days cannot be boolean"
        if isinstance(raw_d, str):
            if not re.fullmatch(r"\d+", raw_d.strip()):
                return False, f"days string must be a plain integer, got {raw_d!r}"
            days_i = int(raw_d.strip())
        elif isinstance(raw_d, int):
            days_i = raw_d
        elif isinstance(raw_d, float):
            if not math.isfinite(raw_d) or not raw_d.is_integer():
                return False, f"invalid float days: {raw_d!r}"
            days_i = int(raw_d)
        else:
            return False, f"invalid days type: {type(raw_d).__name__}"
        if not (1 <= days_i <= 14):
            return False, f"days must be an integer in [1, 14], got {raw_d!r}"

    return True, None


def find_malformed_numbers(text: str) -> List[str]:
    """Detect unsafe numeric forms like `.5`, `1,5`, `2,4` that could misparse."""
    normalized = str(text).translate(_DEVANAGARI_DIGITS)
    bad: List[str] = []
    for m in _LEADING_DOT_DEC_RE.findall(normalized):
        bad.append(f"malformed_decimal:{m}")
    for m in _BAD_COMMA_GROUP_RE.findall(normalized):
        if not _VALID_INT_GROUP_RE.match(m):
            bad.append(f"malformed_grouping:{m}")
    return bad


def find_spelled_number_words(text: str) -> List[str]:
    """Detect spelled-out Hindi/Marwari/English number words that bypass digit checks."""
    nfc = unicodedata.normalize("NFC", str(text or ""))
    cleaned = re.sub(r"[।॥,.?!;:'\"()\-_/\\]+", " ", nfc)
    tokens = [tok.strip().lower() for tok in cleaned.split() if tok.strip()]
    found: List[str] = []
    for tok in tokens:
        if tok in _UNAMBIGUOUS_NUMBER_WORDS:
            found.append(tok)
    for num_w, unit_w in _SMALL_NUM_WITH_UNIT_RE.findall(cleaned):
        phrase = f"{num_w.lower()} {unit_w.lower()}"
        if phrase in _ALLOWED_UNIT_BASIS_PHRASES:
            continue
        found.append(phrase)
    return found


def _canonicalize_num_str(raw: str) -> str:
    clean = raw.replace(",", "")
    neg = clean.startswith("-")
    body = clean[1:] if neg else clean
    if "." in body:
        body = body.rstrip("0").rstrip(".") or "0"
    if body == "0":
        return "0"
    # Strip leading zeros on integers (e.g. 05 -> 5), preserve 0.5
    if "." not in body:
        body = body.lstrip("0") or "0"
    elif body.startswith("0") and not body.startswith("0."):
        body = body.lstrip("0")
        if body.startswith("."):
            body = "0" + body
    return f"-{body}" if neg else body


def extract_numbers(text: str) -> Set[str]:
    """
    Extract canonical signed numeric tokens from text (handling both Arabic and Devanagari
    digits, stripping valid thousands separators like 24,500 -> 24500, and preserving leading
    minus signs on negative numbers like -9 while keeping ranges like 10-12 as {10, 12}).
    """
    normalized = str(text).translate(_DEVANAGARI_DIGITS)
    nums: Set[str] = set()
    for match in _SIGNED_NUM_RE.findall(normalized):
        nums.add(_canonicalize_num_str(match))
    return nums


def execute_tool_call(tool_call: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute a flat `<tool_call>` JSON object deterministically and return a structured
    `<tool_result>` dict. Never raises on unknown entities (returns `status="not_found"`).
    """
    valid, err = validate_tool_call_schema(tool_call)
    if not valid:
        return {"status": "invalid", "error": err or "invalid tool_call"}

    intent = str(tool_call["intent"]).strip()
    if intent in NON_ACTION_INTENTS:
        return {"status": "no_tool_needed", "intent": intent}

    if intent == "mandi_price":
        return _run_mandi_price(tool_call)
    if intent == "weather_forecast":
        return _run_weather_forecast(tool_call)
    if intent == "govt_scheme":
        return _run_govt_scheme(tool_call)
    return _run_crop_advisory(tool_call)


def _run_mandi_price(call: Dict[str, Any]) -> Dict[str, Any]:
    raw_crop = call.get("crop")
    raw_mandi = call.get("mandi")
    price_type = str(call.get("price_type", "")).lower().strip()
    day = str(call.get("day") or "today").strip() or "today"

    if not raw_crop:
        return {"status": "missing_slot", "intent": "mandi_price", "missing": ["crop"]}
    if not raw_mandi and price_type != "msp":
        return {"status": "missing_slot", "intent": "mandi_price", "missing": ["mandi"]}

    crops = [c for c in normalize_slot_value(raw_crop, CROP_ALIASES).split(",") if c]
    mandis = (
        [m for m in normalize_slot_value(raw_mandi, MANDI_ALIASES).split(",") if m]
        if raw_mandi
        else ["rajasthan_state"]
    )

    quotes: List[Dict[str, Any]] = []
    missing_entities: List[str] = []
    is_yesterday = day.lower() == "yesterday"

    for mandi in mandis:
        if mandi != "rajasthan_state" and mandi not in MANDI_OFFSETS:
            missing_entities.append(f"mandi:{mandi}")
            continue
        offset = MANDI_OFFSETS.get(mandi, 0)
        for crop in crops:
            base = BASE_CROP_PRICES.get(crop)
            if base is None:
                missing_entities.append(f"crop:{crop}")
                continue

            # MSP-only lookup without a mandi: return ONLY official MSP (no fabricated state market quote)
            if mandi == "rajasthan_state" and price_type == "msp":
                if base["msp"] is None:
                    missing_entities.append(f"msp:{crop}")
                    continue
                quotes.append(
                    {
                        "mandi": "rajasthan_state",
                        "crop": crop,
                        "day": day,
                        "price_type": "msp",
                        "msp_inr_per_qtl": int(base["msp"]),
                        "unit": "INR/quintal",
                    }
                )
                continue

            today_modal = max(100, int(base["modal"]) + offset)
            today_min = max(100, int(base["min"]) + offset)
            today_max = max(100, int(base["max"]) + offset)
            delta = int(base["delta"])

            if is_yesterday:
                modal = max(100, today_modal - delta)
                min_p = max(100, today_min - delta)
                max_p = max(100, today_max - delta)
                quote: Dict[str, Any] = {
                    "mandi": mandi,
                    "crop": crop,
                    "day": "yesterday",
                    "min_price": min_p,
                    "modal_price": modal,
                    "max_price": max_p,
                    "unit": "INR/quintal",
                    "arrival_qtl": int(base["arrival_qtl"]),
                }
            else:
                modal, min_p, max_p = today_modal, today_min, today_max
                quote = {
                    "mandi": mandi,
                    "crop": crop,
                    "day": day,
                    "min_price": min_p,
                    "modal_price": modal,
                    "max_price": max_p,
                    "unit": "INR/quintal",
                    "trend": base["trend"],
                    "change_vs_yesterday": delta,
                    "arrival_qtl": int(base["arrival_qtl"]),
                }

            if base["msp"] is not None:
                quote["msp_inr_per_qtl"] = int(base["msp"])
            if "modal_per_kg" in base:
                quote["modal_price_per_kg"] = max(1, round(modal / 100))
            if call.get("quantity_qtl") is not None:
                qty = float(call["quantity_qtl"])
                quote["quantity_qtl"] = int(qty) if qty.is_integer() else qty
                quote["estimated_total_inr"] = int(round(qty * modal))
            quotes.append(quote)

    if not quotes:
        return {
            "status": "not_found",
            "intent": "mandi_price",
            "snapshot_date": SNAPSHOT_DATE,
            "missing_entities": missing_entities,
            "message": "Requested mandi or crop rate is not available in today's snapshot.",
        }

    result: Dict[str, Any] = {
        "status": "ok",
        "intent": "mandi_price",
        "snapshot_date": SNAPSHOT_DATE,
        "quotes": quotes,
    }
    if missing_entities:
        result["missing_entities"] = missing_entities
    return result


_WEATHER_DAILY_SHIFTS = (
    (0, 0, 0, 0),     # offset 0: today
    (1, 1, 5, -2),    # offset 1: tomorrow
    (-1, 0, 10, 2),   # offset 2
    (-1, -1, 5, 3),   # offset 3
    (0, 1, -5, -1),   # offset 4
    (1, 2, -5, -1),   # offset 5
    (1, 1, 0, 0),     # offset 6
    (0, 0, 5, 1),     # offset 7
)


def _weather_day_snapshot(base: Dict[str, Any], offset: int) -> Dict[str, Any]:
    """Single canonical indexed daily weather function so tomorrow == next_N_days[0]."""
    d_min, d_max, d_rain, d_wind = _WEATHER_DAILY_SHIFTS[offset % len(_WEATHER_DAILY_SHIFTS)]
    min_t = max(0, int(base["min_temp_c"]) + d_min)
    max_t = max(min_t + 6, int(base["max_temp_c"]) + d_max)
    rain_p = min(95, max(0, int(base["rain_prob_pct"]) + d_rain))
    wind_k = max(4, int(base["wind_kmph"]) + d_wind)
    return {
        "day_offset": offset,
        "min_temp_c": min_t,
        "max_temp_c": max_t,
        "rain_prob_pct": rain_p,
        "wind_kmph": wind_k,
    }


def _weather_for_horizon(base: Dict[str, Any], day: str, days: Optional[int]) -> Optional[Dict[str, Any]]:
    """Produce coherent, horizon-specific weather values from one indexed daily model."""
    if days is not None:
        if days == 1:
            snap = _weather_day_snapshot(base, offset=1 if day.lower() == "tomorrow" else 0)
            return {
                **base,
                "day": "tomorrow" if day.lower() == "tomorrow" else "today",
                "forecast_days": 1,
                "min_temp_c": snap["min_temp_c"],
                "max_temp_c": snap["max_temp_c"],
                "rain_prob_pct": snap["rain_prob_pct"],
                "wind_kmph": snap["wind_kmph"],
            }
        daily = [_weather_day_snapshot(base, offset=off) for off in range(1, days + 1)]
        return {
            **base,
            "day": f"next_{days}_days",
            "forecast_days": days,
            "min_temp_c": min(d["min_temp_c"] for d in daily),
            "max_temp_c": max(d["max_temp_c"] for d in daily),
            "rain_prob_pct": max(d["rain_prob_pct"] for d in daily),
            "wind_kmph": max(d["wind_kmph"] for d in daily),
            "daily_forecast": daily,
        }

    d_low = day.lower()
    if d_low in ("yesterday", "past"):
        return None
    if d_low == "tomorrow":
        snap = _weather_day_snapshot(base, offset=1)
        return {
            **base,
            "day": "tomorrow",
            "min_temp_c": snap["min_temp_c"],
            "max_temp_c": snap["max_temp_c"],
            "rain_prob_pct": snap["rain_prob_pct"],
            "wind_kmph": snap["wind_kmph"],
        }
    if d_low == "tonight":
        night_t = max(0, int(base["min_temp_c"]) - 1)
        return {
            **base,
            "day": "tonight",
            "min_temp_c": night_t,
            "night_temp_c": night_t,
        }
    if d_low == "today_evening":
        return {
            **base,
            "day": "today_evening",
            "evening_temp_c": max(int(base["min_temp_c"]) + 4, int(base["max_temp_c"]) - 5),
        }
    if d_low == "today":
        return {**base, "day": "today"}
    return None


def _run_weather_forecast(call: Dict[str, Any]) -> Dict[str, Any]:
    raw_dist = call.get("district") or call.get("mandi")
    if not raw_dist:
        return {"status": "missing_slot", "intent": "weather_forecast", "missing": ["district"]}

    dists = [d for d in normalize_slot_value(raw_dist, MANDI_ALIASES).split(",") if d]
    day = str(call.get("day") or "today").strip() or "today"
    days = int(float(call["days"])) if call.get("days") is not None else None

    if len(dists) == 1:
        dist = dists[0]
        weather = WEATHER_TABLE.get(dist)
        if weather is None:
            return {
                "status": "not_found",
                "intent": "weather_forecast",
                "snapshot_date": SNAPSHOT_DATE,
                "district": dist,
                "message": f"Weather forecast not available for district '{dist}'.",
            }
        horizon = _weather_for_horizon(weather, day=day, days=days)
        if horizon is None:
            return {
                "status": "not_found",
                "intent": "weather_forecast",
                "snapshot_date": SNAPSHOT_DATE,
                "district": dist,
                "message": f"Historical or unsupported weather horizon '{day}' is not available.",
            }
        return {
            "status": "ok",
            "intent": "weather_forecast",
            "snapshot_date": SNAPSHOT_DATE,
            "district": dist,
            **horizon,
        }

    forecasts: List[Dict[str, Any]] = []
    missing_districts: List[str] = []
    for dist in dists:
        weather = WEATHER_TABLE.get(dist)
        if weather is None:
            missing_districts.append(dist)
            continue
        horizon = _weather_for_horizon(weather, day=day, days=days)
        if horizon is None:
            return {
                "status": "not_found",
                "intent": "weather_forecast",
                "snapshot_date": SNAPSHOT_DATE,
                "message": f"Historical or unsupported weather horizon '{day}' is not available.",
            }
        forecasts.append({"district": dist, **horizon})

    if not forecasts:
        return {
            "status": "not_found",
            "intent": "weather_forecast",
            "snapshot_date": SNAPSHOT_DATE,
            "missing_entities": [f"district:{d}" for d in missing_districts],
            "message": "Weather forecast not available for requested districts.",
        }

    res: Dict[str, Any] = {
        "status": "ok",
        "intent": "weather_forecast",
        "snapshot_date": SNAPSHOT_DATE,
        "forecasts": forecasts,
    }
    if missing_districts:
        res["missing_entities"] = [f"district:{d}" for d in missing_districts]
    return res


def _run_govt_scheme(call: Dict[str, Any]) -> Dict[str, Any]:
    raw_scheme = call.get("scheme")
    if not raw_scheme:
        return {"status": "missing_slot", "intent": "govt_scheme", "missing": ["scheme"]}

    schemes = [s for s in normalize_slot_value(raw_scheme, SCHEME_ALIASES).split(",") if s]
    query = str(call.get("query", "general"))

    if len(schemes) == 1:
        scheme = schemes[0]
        info = SCHEME_TABLE.get(scheme)
        if info is None:
            return {
                "status": "not_found",
                "intent": "govt_scheme",
                "scheme": scheme,
                "message": f"Scheme '{scheme}' details are not in the verified Rajasthan scheme table.",
            }
        return {
            "status": "ok",
            "intent": "govt_scheme",
            "scheme": scheme,
            "query": query,
            **info,
        }

    found: List[Dict[str, Any]] = []
    missing_schemes: List[str] = []
    for scheme in schemes:
        info = SCHEME_TABLE.get(scheme)
        if info is None:
            missing_schemes.append(scheme)
            continue
        found.append({"scheme": scheme, **info})

    if not found:
        return {
            "status": "not_found",
            "intent": "govt_scheme",
            "missing_entities": [f"scheme:{s}" for s in missing_schemes],
            "message": "Requested scheme details are not in the verified Rajasthan scheme table.",
        }

    res: Dict[str, Any] = {
        "status": "ok",
        "intent": "govt_scheme",
        "query": query,
        "schemes": found,
    }
    if missing_schemes:
        res["missing_entities"] = [f"scheme:{s}" for s in missing_schemes]
    return res


def _run_crop_advisory(call: Dict[str, Any]) -> Dict[str, Any]:
    raw_crop = call.get("crop")
    raw_issue = call.get("issue")
    if not raw_crop and not raw_issue:
        return {"status": "missing_slot", "intent": "crop_advisory", "missing": ["crop", "issue"]}
    if not raw_crop:
        return {"status": "missing_slot", "intent": "crop_advisory", "missing": ["crop"]}
    if not raw_issue or not str(raw_issue).strip():
        return {"status": "missing_slot", "intent": "crop_advisory", "missing": ["issue"]}

    crops = [c for c in normalize_slot_value(raw_crop, CROP_ALIASES).split(",") if c]
    raw_issue_str = str(raw_issue).strip()
    issue_key = raw_issue_str.lower().replace("-", "_").replace(" ", "_")
    canonical_issue = ADVISORY_ISSUE_ALIASES.get(
        raw_issue_str, ADVISORY_ISSUE_ALIASES.get(issue_key, issue_key)
    )

    advisories: List[Dict[str, Any]] = []
    missing_pairs: List[str] = []
    for crop in crops:
        entry = ADVISORY_TABLE.get((crop, canonical_issue))
        if entry is not None:
            advisories.append({"crop": crop, "issue": canonical_issue, **entry})
        else:
            missing_pairs.append(f"{crop}:{canonical_issue}")

    if not advisories:
        return {
            "status": "not_found",
            "intent": "crop_advisory",
            "crop": ",".join(crops),
            "issue": canonical_issue,
            "missing_entities": missing_pairs,
            "message": "Specific crop advisory entry not found; consult local Krishi Vigyan Kendra.",
        }

    res: Dict[str, Any] = {
        "status": "ok",
        "intent": "crop_advisory",
        "advisories": advisories,
    }
    if missing_pairs:
        res["missing_entities"] = missing_pairs
    return res


def format_tool_result(tool_result: Dict[str, Any]) -> str:
    """Serialize a deterministic tool result into the `<tool_result>...</tool_result>` tag."""
    return f"<tool_result>{json.dumps(tool_result, ensure_ascii=False, separators=(',', ':'))}</tool_result>"


# ---- Typed Fact & Field-Aware Grounding Verifier ----

def _collect_factual_numbers(obj: Any, include_arrival: bool = False) -> Set[str]:
    """Recursively collect numeric values from factual fields only (excluding metadata keys)."""
    nums: Set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _METADATA_KEYS:
                continue
            if k == "arrival_qtl" and not include_arrival:
                continue
            nums |= _collect_factual_numbers(v, include_arrival=include_arrival)
    elif isinstance(obj, list):
        for item in obj:
            nums |= _collect_factual_numbers(item, include_arrival=include_arrival)
    elif isinstance(obj, bool):
        return nums
    elif isinstance(obj, (int, float)):
        nums.add(_canonicalize_num_str(str(obj)))
        if obj < 0:
            # Allow unsigned magnitude ONLY for delta/change descriptions checked separately for sign direction
            nums.add(_canonicalize_num_str(str(abs(obj))))
    elif isinstance(obj, str):
        nums |= extract_numbers(obj)
    return nums


_CLAUSE_SPLIT_RE = re.compile(r"(?:[,।;!?]|\s+(?:अर|और|तथा|एवं|लेकिन|पर|जबकि)\s+)")


def _check_mandi_semantics(reply_norm: str, tool_result: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    quotes = tool_result.get("quotes") or []
    if not quotes:
        return errors

    qtl_prices: Set[str] = set()
    kg_prices: Set[str] = set()
    msp_prices: Set[str] = set()
    min_prices: Set[str] = set()
    max_prices: Set[str] = set()
    primary_price_like: Set[str] = set()
    deltas: List[int] = []

    for q in quotes:
        for k in ("min_price", "modal_price", "max_price", "msp_inr_per_qtl"):
            if q.get(k) is not None:
                val_s = _canonicalize_num_str(str(q[k]))
                qtl_prices.add(val_s)
                primary_price_like.add(val_s)
        if q.get("msp_inr_per_qtl") is not None:
            msp_prices.add(_canonicalize_num_str(str(q["msp_inr_per_qtl"])))
        if q.get("min_price") is not None:
            min_prices.add(_canonicalize_num_str(str(q["min_price"])))
        if q.get("max_price") is not None:
            max_prices.add(_canonicalize_num_str(str(q["max_price"])))
        if q.get("estimated_total_inr") is not None:
            primary_price_like.add(_canonicalize_num_str(str(q["estimated_total_inr"])))
        if q.get("modal_price_per_kg") is not None:
            val_s = _canonicalize_num_str(str(q["modal_price_per_kg"]))
            kg_prices.add(val_s)
            primary_price_like.add(val_s)
        if q.get("change_vs_yesterday") is not None:
            deltas.append(int(q["change_vs_yesterday"]))

    # Require at least one primary grounded price (delta alone MUST NOT satisfy mandi_price!)
    reply_nums = extract_numbers(reply_norm)
    if not (reply_nums & primary_price_like):
        errors.append("missing_grounded_price")

    # Unit check: "<num> रुपया किलो / प्रति kg / प्रति किग्रा" must NOT cite a quintal rate
    for m in re.finditer(
        r"(\d+(?:,\d{2,3})*(?:\.\d+)?)\s*(?:रुपया|रुपये|रुपए|रुपियां|₹)?\s*(?:प्रति\s*|per\s*)?(?:किलो|किग्रा|kg)(?=$|[\s,।?!()\-])",
        reply_norm,
        flags=re.IGNORECASE,
    ):
        num_s = _canonicalize_num_str(m.group(1))
        if kg_prices:
            if num_s not in kg_prices:
                errors.append(f"unit_mismatch_per_kg:{num_s}")
        else:
            errors.append(f"unsupported_per_kg_claim:{num_s}")

    # Unit check: "<num> रुपया क्विंटल" must belong to quintal price fields (never arrival_qtl/delta)
    for m in re.finditer(
        r"(\d+(?:,\d{2,3})*(?:\.\d+)?)\s*(?:रुपया|रुपये|रुपए|रुपियां|₹)\s*(?:प्रति\s*)?क्विंटल",
        reply_norm,
    ):
        num_s = _canonicalize_num_str(m.group(1))
        if num_s not in qtl_prices:
            errors.append(f"field_mismatch_quintal_price:{num_s}")

    # MSP binding: numbers immediately paired with MSP / एमएसपी must match msp_inr_per_qtl
    if msp_prices:
        for m in re.finditer(
            r"(?:एमएसपी|msp|समर्थन\s*मूल्य)[^\d]{0,18}(\d+(?:,\d{2,3})*(?:\.\d+)?)",
            reply_norm,
            flags=re.IGNORECASE,
        ):
            num_s = _canonicalize_num_str(m.group(1))
            if num_s not in msp_prices:
                errors.append(f"msp_price_mismatch:{num_s}")

    # Single-label min & max checks (catches both swapped min/max AND "न्यूनतम 25800" alone!)
    min_match = re.search(r"(?:कम\s*सूं\s*कम|न्यूनतम)(?:\s*भाव)?\s*(\d+(?:,\d{2,3})*(?:\.\d+)?)", reply_norm)
    max_match = re.search(r"(?:ऊपर\s*में|ऊपर|अधिकतम)(?:\s*भाव)?\s*(\d+(?:,\d{2,3})*(?:\.\d+)?)", reply_norm)
    if min_match and min_prices:
        min_s = _canonicalize_num_str(min_match.group(1))
        if min_s not in min_prices:
            errors.append(f"min_price_mismatch:{min_s}")
    if max_match and max_prices:
        max_s = _canonicalize_num_str(max_match.group(1))
        if max_s not in max_prices:
            errors.append(f"max_price_mismatch:{max_s}")
    if min_match and max_match:
        if float(min_match.group(1).replace(",", "")) > float(max_match.group(1).replace(",", "")):
            errors.append("swapped_min_max")

    # Multi-quote clause-local entity-to-price binding (prevents swapping Barmer & Nagaur prices!)
    if len(quotes) >= 2:
        mandi_surfaces: Dict[str, Set[str]] = {}
        for surf, canon in MANDI_ALIASES.items():
            mandi_surfaces.setdefault(canon, set()).add(surf.lower())
        crop_surfaces: Dict[str, Set[str]] = {}
        for surf, canon in CROP_ALIASES.items():
            crop_surfaces.setdefault(canon, set()).add(surf.lower())

        quote_mandis = {q["mandi"] for q in quotes}
        quote_crops = {q["crop"] for q in quotes}
        for clause in _CLAUSE_SPLIT_RE.split(reply_norm):
            c_low = clause.lower()
            c_nums = extract_numbers(clause) & primary_price_like
            if not c_nums:
                continue
            if len(quote_mandis) >= 2:
                matched_m = [
                    m for m in quote_mandis
                    if any(s in c_low for s in mandi_surfaces.get(m, {m}))
                ]
                if len(matched_m) == 1:
                    allowed_m = {
                        _canonicalize_num_str(str(q[k]))
                        for q in quotes
                        if q["mandi"] == matched_m[0]
                        for k in ("min_price", "modal_price", "max_price", "msp_inr_per_qtl", "estimated_total_inr")
                        if q.get(k) is not None
                    }
                    bad_m = sorted(c_nums - allowed_m)
                    if bad_m:
                        errors.append(f"entity_price_swap:{matched_m[0]}:{bad_m[0]}")
            if len(quote_crops) >= 2:
                matched_c = [
                    c for c in quote_crops
                    if any(s in c_low for s in crop_surfaces.get(c, {c}))
                ]
                if len(matched_c) == 1:
                    allowed_c = {
                        _canonicalize_num_str(str(q[k]))
                        for q in quotes
                        if q["crop"] == matched_c[0]
                        for k in ("min_price", "modal_price", "max_price", "msp_inr_per_qtl", "estimated_total_inr")
                        if q.get(k) is not None
                    }
                    bad_c = sorted(c_nums - allowed_c)
                    if bad_c:
                        errors.append(f"entity_price_swap:{matched_c[0]}:{bad_c[0]}")

    # Trend direction check for single-quote replies mentioning delta
    if len(deltas) == 1:
        delta = deltas[0]
        d_str = str(abs(delta))
        for m in re.finditer(rf"(?<!\d){re.escape(d_str)}(?!\d)", reply_norm):
            window = reply_norm[max(0, m.start() - 25) : min(len(reply_norm), m.end() + 25)]
            if delta > 0 and any(w in window for w in _DECREASE_MARKERS):
                errors.append(f"trend_direction_mismatch:+{d_str}_described_as_down")
            elif delta < 0 and any(w in window for w in _INCREASE_MARKERS):
                errors.append(f"trend_direction_mismatch:-{d_str}_described_as_up")

    return errors


def _check_weather_semantics(
    reply_norm: str,
    tool_result: Dict[str, Any],
    extra_allowed_nums: Optional[Set[str]] = None,
) -> List[str]:
    errors: List[str] = []
    entries = tool_result.get("forecasts") or [tool_result]

    min_temps: Set[str] = set()
    max_temps: Set[str] = set()
    temps: Set[str] = set()
    rain_pcts: Set[str] = set()
    humidity_pcts: Set[str] = set()
    for e in entries:
        for k in ("min_temp_c", "night_temp_c"):
            if e.get(k) is not None:
                v = _canonicalize_num_str(str(e[k]))
                min_temps.add(v)
                temps.add(v)
        for k in ("max_temp_c", "evening_temp_c"):
            if e.get(k) is not None:
                v = _canonicalize_num_str(str(e[k]))
                max_temps.add(v)
                temps.add(v)
        if e.get("rain_prob_pct") is not None:
            rain_pcts.add(_canonicalize_num_str(str(e["rain_prob_pct"])))
        if e.get("humidity_pct") is not None:
            humidity_pcts.add(_canonicalize_num_str(str(e["humidity_pct"])))
        for d in e.get("daily_forecast") or []:
            v_min = _canonicalize_num_str(str(d["min_temp_c"]))
            v_max = _canonicalize_num_str(str(d["max_temp_c"]))
            min_temps.add(v_min)
            max_temps.add(v_max)
            temps.add(v_min)
            temps.add(v_max)
            rain_pcts.add(_canonicalize_num_str(str(d["rain_prob_pct"])))

    # Temperature numbers paired with "डिग्री" (do NOT parse dash in ranges like "9-24 डिग्री" as -24!)
    extra_t = extra_allowed_nums or set()
    for m in re.finditer(r"(?:(?:^|[\s(\[=:{])(-\d+(?:\.\d+)?)|(\d+(?:\.\d+)?))\s*डिग्री", reply_norm):
        raw_num = m.group(1) or m.group(2)
        num_s = _canonicalize_num_str(raw_num)
        if num_s not in temps and num_s not in extra_t:
            errors.append(f"weather_temp_mismatch:{num_s}")

    # Min / max temperature binding (catches swapped "न्यूनतम 24 डिग्री अर अधिकतम 9 डिग्री")
    min_t_m = re.search(r"न्यूनतम(?:\s*तापमान)?\s*(-?\d+(?:\.\d+)?)", reply_norm)
    max_t_m = re.search(r"अधिकतम(?:\s*तापमान)?\s*(-?\d+(?:\.\d+)?)", reply_norm)
    if min_t_m and min_temps and _canonicalize_num_str(min_t_m.group(1)) not in min_temps:
        errors.append(f"weather_min_temp_mismatch:{_canonicalize_num_str(min_t_m.group(1))}")
    if max_t_m and max_temps and _canonicalize_num_str(max_t_m.group(1)) not in max_temps:
        errors.append(f"weather_max_temp_mismatch:{_canonicalize_num_str(max_t_m.group(1))}")

    # Clause-local percent matching (fixes "बारिश 15 परसेंट अर नमी 42 परसेंट" false rejection!)
    for clause in _CLAUSE_SPLIT_RE.split(reply_norm):
        c_low = clause.lower()
        is_rain = any(w in c_low for w in ("बारिश", "मेह", "बरसात", "ओळ", "ओल", "मावठ", "rain"))
        is_hum = any(w in c_low for w in ("नमी", "आर्द्रता", "humidity"))
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:परसेंट|प्रतिशत|%)", clause):
            num_s = _canonicalize_num_str(m.group(1))
            if is_hum and not is_rain:
                if num_s not in humidity_pcts:
                    errors.append(f"weather_humidity_pct_mismatch:{num_s}")
            elif is_rain and not is_hum:
                if num_s not in rain_pcts:
                    errors.append(f"weather_rain_pct_mismatch:{num_s}")
            elif is_rain and is_hum:
                if num_s not in (rain_pcts | humidity_pcts):
                    errors.append(f"weather_pct_mismatch:{num_s}")

    return errors


def _check_scheme_semantics(reply_norm: str, tool_result: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    entries = tool_result.get("schemes") or [tool_result]

    installment_inr_vals: Set[str] = set()
    annual_inr_vals: Set[str] = set()
    pct_vals: Set[str] = set()
    for e in entries:
        if e.get("installment_inr") is not None:
            installment_inr_vals.add(_canonicalize_num_str(str(e["installment_inr"])))
        for k in ("annual_benefit_inr", "extra_annual_benefit_inr", "combined_with_pm_kisan_inr"):
            if e.get(k) is not None:
                annual_inr_vals.add(_canonicalize_num_str(str(e[k])))
        for k, v in e.items():
            if k.endswith("_pct") and isinstance(v, (int, float)):
                pct_vals.add(_canonicalize_num_str(str(v)))

    # Bind installment rupee amounts strictly to installment_inr (NEVER installments_per_year=3!)
    if installment_inr_vals:
        for m in re.finditer(
            r"(?:हर\s*किस्त|प्रत्येक\s*किस्त|एक\s*किस्त)[^\d]{0,16}(\d+(?:,\d{2,3})*)\s*(?:रुपया|रुपये|रुपए|₹)",
            reply_norm,
        ):
            num_s = _canonicalize_num_str(m.group(1))
            if num_s not in installment_inr_vals:
                errors.append(f"scheme_installment_mismatch:{num_s}")

    if annual_inr_vals:
        for m in re.finditer(
            r"(?:हर\s*साल|सालाना|वार्षिक)[^\d]{0,20}(\d+(?:,\d{2,3})*)\s*(?:रुपया|रुपये|रुपए|₹)",
            reply_norm,
        ):
            num_s = _canonicalize_num_str(m.group(1))
            if num_s not in annual_inr_vals:
                errors.append(f"scheme_annual_mismatch:{num_s}")

    if pct_vals:
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:परसेंट|प्रतिशत|%)", reply_norm):
            num_s = _canonicalize_num_str(m.group(1))
            if num_s not in pct_vals:
                errors.append(f"scheme_pct_mismatch:{num_s}")

    return errors


def _check_advisory_semantics(reply_norm: str, tool_result: Dict[str, Any]) -> List[str]:
    """
    Field-aware agronomy safety check (prevents e.g. citing `75% WP` concentration as `75 ग्राम`
    dosage per liter or confusing timing days with chemical quantity!).
    """
    errors: List[str] = []
    advisories = tool_result.get("advisories") or []
    if not advisories:
        return errors

    dosage_nums: Set[str] = set()
    rate_kg_nums: Set[str] = set()
    day_nums: Set[str] = set()
    pct_nums: Set[str] = set()

    for adv in advisories:
        for k in ("dosage", "pre_emergence_option"):
            if adv.get(k):
                dosage_nums |= extract_numbers(str(adv[k]))
        # Also catch dosage numbers embedded in precaution/remedy ONLY when next to g/ml/L
        for k in ("precaution", "remedy"):
            txt = str(adv.get(k) or "")
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:g|gm|ml|L|kg)\b", txt, flags=re.IGNORECASE):
                dosage_nums.add(_canonicalize_num_str(m.group(1)))
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", txt):
                pct_nums.add(_canonicalize_num_str(m.group(1)))
        for k in ("seed_rate_kg_per_ha", "urea_kg_per_ha", "dap_kg_per_ha"):
            if adv.get(k) is not None:
                v = _canonicalize_num_str(str(adv[k]))
                rate_kg_nums.add(v)
                dosage_nums.add(v)
        for k in ("days_after_sowing", "maturity_days"):
            if adv.get(k) is not None:
                day_nums.add(_canonicalize_num_str(str(adv[k])))
        for k in ("timing", "precaution", "remedy", "best_window"):
            txt = str(adv.get(k) or "")
            for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:to\s*(\d+(?:\.\d+)?)\s*)?days?", txt, flags=re.IGNORECASE):
                day_nums.add(_canonicalize_num_str(m.group(1)))
                if m.group(2):
                    day_nums.add(_canonicalize_num_str(m.group(2)))
        for k in ("water_saving_pct", "yield_gain_pct"):
            if adv.get(k) is not None:
                pct_nums.add(_canonicalize_num_str(str(adv[k])))
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", str(adv.get("indicator") or "")):
            pct_nums.add(_canonicalize_num_str(m.group(1)))

    # Chemical/seed quantity claims (ग्राम/मिली/एमएल/लीटर/किलो) MUST come from dosage/rate fields, NEVER % WP concentration!
    for m in re.finditer(
        r"(\d+(?:\.\d+)?)\s*(?:ग्राम|gm|g|मिली|एमएल|ml|लीटर|किलो|kg)(?=$|[\s,।?!()\-])",
        reply_norm,
        flags=re.IGNORECASE,
    ):
        num_s = _canonicalize_num_str(m.group(1))
        if num_s not in dosage_nums:
            errors.append(f"advisory_dosage_mismatch:{num_s}")

    # Day/timing claims must match day fields
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:दिन|days?)(?=$|[\s,।?!()\-])", reply_norm, flags=re.IGNORECASE):
        num_s = _canonicalize_num_str(m.group(1))
        if day_nums and num_s not in day_nums:
            errors.append(f"advisory_days_mismatch:{num_s}")

    # Percent claims must match % fields
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:परसेंट|प्रतिशत|%)", reply_norm):
        num_s = _canonicalize_num_str(m.group(1))
        if num_s not in pct_nums:
            errors.append(f"advisory_pct_mismatch:{num_s}")

    return errors


def _collect_monetary_lakh_and_inr(obj: Any) -> Tuple[Set[str], Set[str]]:
    """Collect explicit `*_lakh` values and `*_inr` values for strict lakh-scaling validation."""
    lakh_vals: Set[str] = set()
    inr_vals: Set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.endswith("_lakh") and isinstance(v, (int, float)) and not isinstance(v, bool):
                lakh_vals.add(_canonicalize_num_str(str(v)))
            elif k.endswith("_inr") and isinstance(v, (int, float)) and not isinstance(v, bool):
                inr_vals.add(_canonicalize_num_str(str(v)))
            elif isinstance(v, (dict, list)):
                sub_l, sub_i = _collect_monetary_lakh_and_inr(v)
                lakh_vals |= sub_l
                inr_vals |= sub_i
    elif isinstance(obj, list):
        for item in obj:
            sub_l, sub_i = _collect_monetary_lakh_and_inr(item)
            lakh_vals |= sub_l
            inr_vals |= sub_i
    return lakh_vals, inr_vals


def verify_reply_grounded(
    reply_text: str,
    tool_result: Optional[Dict[str, Any]],
    user_text: str = "",
    extra_allowed_nums: Optional[Sequence[str]] = None,
) -> Tuple[bool, List[str]]:
    """
    Adversarial-hardened deterministic grounding verifier (`r_grounded` core check).

    Enforces:
    1. NFC normalization + rejects malformed numbers (`.5`, `1,5`) and spelled-out number words
       (`बत्तीस हजार`, `साठ`, `आधा`, etc.) while allowing idiomatic unit-basis `एक लीटर`/`एक किस्त`.
    2. For `not_found`, `missing_slot`, `invalid`: forbids ANY digits or number words, and
       for `not_found` requires an explicit unavailability phrase (not bare `कोनी`/`माफ करजो`).
    3. Excludes metadata (`date`, `snapshot_date`) and unmentioned `arrival_qtl` from allowed
       numbers; resolves `X लाख` strictly against monetary `*_lakh`/`*_inr` fields.
    4. Checks field/unit/entity/direction semantics across ALL 4 action intents (`mandi_price`,
       `weather_forecast`, `govt_scheme`, `crop_advisory`).
    """
    reply_str = unicodedata.normalize("NFC", str(reply_text or "").strip())
    reply_norm = reply_str.translate(_DEVANAGARI_DIGITS)
    errors: List[str] = []

    # 1. Malformed numbers are always rejected
    errors.extend(find_malformed_numbers(reply_norm))

    # 2. Check spelled-out number words
    spelled = find_spelled_number_words(reply_norm)
    status = tool_result.get("status") if isinstance(tool_result, dict) else None

    if status in ("not_found", "missing_slot", "invalid"):
        reply_nums = extract_numbers(reply_norm)
        if reply_nums:
            errors.extend(f"number_in_{status}:{n}" for n in sorted(reply_nums))
        if spelled:
            errors.extend(f"spelled_number_in_{status}:{w}" for w in sorted(set(spelled)))
        if status == "not_found":
            low = reply_str.lower()
            if not any(marker in low for marker in _UNAVAILABILITY_MARKERS):
                errors.append("missing_unavailability_phrase")
        return len(errors) == 0, sorted(set(errors))

    if tool_result is None or status == "no_tool_needed":
        if spelled:
            errors.extend(f"spelled_number:{w}" for w in sorted(set(spelled)))
        reply_nums = extract_numbers(reply_norm)
        if reply_nums:
            allowed_user = extract_numbers(unicodedata.normalize("NFC", user_text))
            for n in sorted(reply_nums - allowed_user):
                errors.append(n)
        return len(errors) == 0, sorted(set(errors))

    # 3. Handle status == "ok": collect strictly factual numbers from tool_result
    include_arrival = any(w in reply_str for w in ("आवक", "arrival"))
    allowed_nums = _collect_factual_numbers(tool_result, include_arrival=include_arrival)
    extra_canon: Set[str] = set()
    if extra_allowed_nums:
        for num in extra_allowed_nums:
            cn = _canonicalize_num_str(str(num))
            allowed_nums.add(cn)
            extra_canon.add(cn)

    # Resolve "<num> लाख" strictly against monetary *_lakh / *_inr fields, and mask resolved spans
    # before running the unscaled membership check (fixes both KCC "7 लाख" false accept and Gopal "1 लाख" false reject!)
    lakh_pattern = re.compile(r"(\d+(?:\.\d+)?)\s*(?:लाख|lakh|lakhs)\b", flags=re.IGNORECASE)
    lakh_matches = list(lakh_pattern.finditer(reply_norm))
    lakh_vals, inr_vals = _collect_monetary_lakh_and_inr(tool_result)
    lakh_all_ok = bool(lakh_matches)
    resolved_lakh_spans: List[Tuple[int, int]] = []
    for m in lakh_matches:
        val_f = float(m.group(1))
        val_s = _canonicalize_num_str(m.group(1))
        scaled_s = _canonicalize_num_str(str(int(round(val_f * 100000))))
        if (val_s in lakh_vals) or (scaled_s in inr_vals):
            resolved_lakh_spans.append(m.span())
        else:
            errors.append(f"ungrounded_lakh:{m.group(0).strip()}")
            lakh_all_ok = False

    for w in sorted(set(spelled)):
        if w in ("लाख", "lakh", "lakhs") and lakh_all_ok:
            continue
        errors.append(f"spelled_number:{w}")

    # 4. Exact numeric membership check on remaining non-lakh spans
    unscaled_text = reply_norm
    for start_i, end_i in reversed(resolved_lakh_spans):
        unscaled_text = unscaled_text[:start_i] + " " + unscaled_text[end_i:]
    reply_nums = extract_numbers(unscaled_text)
    for n in sorted(reply_nums - allowed_nums):
        errors.append(n)

    # 5. Intent-specific typed field/unit/entity/direction semantics across all 4 action intents
    intent = str(tool_result.get("intent", ""))
    if intent == "mandi_price":
        errors.extend(_check_mandi_semantics(reply_norm, tool_result))
    elif intent == "weather_forecast":
        errors.extend(_check_weather_semantics(reply_norm, tool_result, extra_allowed_nums=extra_canon))
    elif intent == "govt_scheme":
        errors.extend(_check_scheme_semantics(reply_norm, tool_result))
    elif intent == "crop_advisory":
        errors.extend(_check_advisory_semantics(reply_norm, tool_result))

    return len(errors) == 0, sorted(set(errors))
