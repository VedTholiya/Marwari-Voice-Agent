"""
Phase P2 Synthetic Farmer Dialogue Factory with Real-ASR Error Injection (Zero Black Boxes).

Generates paired Clean + Noisy-ASR two-step farmer dialogues across all 6 locked intents:
  - Action intents (`mandi_price`, `weather_forecast`, `govt_scheme`, `crop_advisory`):
      user(clean_text | noisy_asr) -> assistant(<tool_call>{JSON}</tool_call>)
      -> user(<tool_result>{deterministic Python JSON}</tool_result>)
      -> assistant(<reply>grounded spoken Marwari/Hindi (<40 words)</reply>)
  - Non-action intents (`clarify`, `out_of_scope`):
      user(clean_text | noisy_asr) -> assistant(<tool_call>{JSON}</tool_call>\\n<reply>...</reply>)

Strict scientific safeguards:
  1. Real-ASR provenance gate: loads ONLY `partition=="validation"` & `allow_p2_noise==True`
     rows from Phase P1 `heldout_val_asr_errors.jsonl` (pinned commit SHA when fetched from HF);
     hard-rejects any `official_test` rows.
  2. Strict zero gold-set leakage: requires 100 distinct Gold-100 prompts; rejects exact,
     substring, space-stripped char 4-gram, and entity-aware word-Jaccard matches on both
     `clean_text` and `noisy_asr`.
  3. Deterministic tool execution & adversarial grounding: every `<tool_call>` passes shared
     strict flat schema validation, every `<tool_result>` comes from `src/evals/tools_mock.py`,
     and `<reply>` passes typed numeric/unit/number-word/not_found grounding (`verify_reply_grounded`).
  4. Query-to-slot alignment (Gate 8): verifies every slot entity in `tool_call` is grounded in
     `clean_text`, every `clarify.missing` slot is absent from `clean_text`, and `noisy_asr` does
     not corrupt one known entity into a different known entity.
  5. Persistent split isolation across ALL rounds: high-cardinality intents (`mandi_price`,
     `weather_forecast`) use pre-partitioned disjoint scenario groups across `train`/`val`/`synth_test`,
     and cross-split exact clean, exact noisy, and char-4gram near-duplicates are hard-blocked.
  6. Fail-closed completeness & per-chunk recovery: tracks per-(split, intent) deficits, checkpoints
     atomically after every chunk (`--resume` supported), aborts BEFORE HF upload if any split or
     intent misses its exact target, and uploads a single atomic commit with SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.asr.eval_asr import levenshtein_ops, normalize_devanagari, script_fidelity_rate
from src.evals.tools_mock import (
    ACTION_INTENTS,
    ADVISORY_TABLE,
    ALL_INTENTS,
    BASE_CROP_PRICES,
    CROP_ALIASES,
    MANDI_ALIASES,
    MANDI_OFFSETS,
    SCHEME_ALIASES,
    SCHEME_TABLE,
    WEATHER_TABLE,
    execute_tool_call,
    extract_numbers,
    format_tool_result,
    validate_tool_call_schema,
    verify_reply_grounded,
)
from src.slm.sft_gemma import TWO_STEP_SYSTEM_PROMPT

DEFAULT_TEACHER_MODEL = "google/gemma-3-27b-it"
DEFAULT_ASR_ERROR_REPO = "Ved-iitm/whisper-v3-turbo-marwari-vaani"
DEFAULT_ASR_ERROR_FILE = "artifacts/heldout_val_asr_errors.jsonl"
DEFAULT_GOLD_JSONL = (
    Path(__file__).resolve().parents[2] / "marwari_gold_eval_kit" / "marwari_gold_100_prompts.jsonl"
)
DEFAULT_OUTPUT_HUB_REPO = "Ved-iitm/marwari-farmer-sft-5k"

INTENT_WEIGHTS: Dict[str, float] = {
    "mandi_price": 0.30,
    "weather_forecast": 0.20,
    "govt_scheme": 0.22,
    "crop_advisory": 0.16,
    "clarify": 0.06,
    "out_of_scope": 0.06,
}

DISJOINT_GROUP_INTENTS = frozenset({"mandi_price", "weather_forecast"})
SHARED_DOMAIN_INTENTS = frozenset({"govt_scheme", "crop_advisory", "clarify", "out_of_scope"})

_WEATHER_EVENTS: Tuple[str, ...] = (
    "rain", "frost", "fog", "wind", "dust_storm", "alert", "hail", "mavath_rain",
)

# Fallback Devanagari phonetic confusions matching real Phase P1 Marwari Whisper errors
_FALLBACK_CHAR_CONFUSIONS: Dict[str, Tuple[str, ...]] = {
    "त": ("द", "ट"),
    "द": ("त", "ड"),
    "क": ("ख", "ग"),
    "ख": ("क",),
    "ग": ("क",),
    "प": ("फ",),
    "फ": ("प",),
    "ब": ("व",),
    "व": ("ब",),
    "स": ("श", "ष"),
    "श": ("स",),
    "ल": ("ळ", "र"),
    "ळ": ("ल",),
    "ड़": ("ड", "र"),
    "ड": ("ड़", "द"),
    "थ": ("ठ",),
    "ठ": ("थ",),
    "ण": ("न",),
    "न": ("ण",),
    "ी": ("ि",),
    "ि": ("ी",),
    "ू": ("ु",),
    "ु": ("ू",),
    "ो": ("ौ", "ॉ"),
    "ौ": ("ो",),
    "ै": ("े",),
    "े": ("ै",),
    "ं": ("",),
}

_MARWARI_COMPOUND_SPLITS: Dict[str, str] = {
    "नागौर": "ना गोर",
    "जीरा": "जी रा",
    "ईसबगोल": "इसब गोल",
    "जोधपुर": "जोद पुर",
    "बीकानेर": "बिका नेर",
    "बाड़मेर": "बाड मेर",
    "मेड़ता": "मेर ता",
    "बाजरी": "बाज री",
    "तारबंदी": "तार बंदी",
    "मूंगफली": "मूंग फली",
    "पीएम-किसान": "पी एम किसान",
    "श्रीगंगानगर": "श्री गंगा नगर",
    "हनुमानगढ़": "हनुमान गढ",
    "सरसों": "सरसो",
    "भाव": "भाओ",
    "कांई": "काई",
    "मौसम": "मोसम",
    "बारिश": "बारीस",
    "सिंचाई": "सिचाई",
    "बीमा": "बिमा",
    "सूचना": "सुचना",
}

_MARKDOWN_RE = re.compile(r"(\*\*|__|```|`|^\s*[-*#]\s|https?://)", re.MULTILINE)
_FORBIDDEN_TAG_RE = re.compile(
    r"</?(?:tool_call|tool_result|reply|start_of_turn|end_of_turn|bos|eos)\b",
    re.IGNORECASE,
)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# ---- Unlisted entities (ASCII canonical slot IDs + Devanagari surface labels) for `not_found` ----
_UNKNOWN_CROPS: Dict[str, str] = {
    "kiwi": "कीवी",
    "dragonfruit": "ड्रैगनफ्रूट",
    "avocado": "अवोकाडो",
    "strawberry": "स्ट्रॉबेरी",
    "coffee": "कॉफी",
}
_UNKNOWN_MANDIS: Dict[str, str] = {
    "shimla": "शिमला",
    "darjeeling": "दार्जिलिंग",
    "gangtok": "गंगटोक",
    "leh": "लेह",
    "panaji": "पणजी",
}
_UNKNOWN_SCHEMES: Dict[str, str] = {
    "kerala_rubber_subsidy": "केरल रबर सब्सिडी योजना",
    "assam_tea_bonus": "असम चाय बोनस योजना",
    "kashmir_saffron_grant": "कश्मीर केसर अनुदान योजना",
}
_UNKNOWN_ADVISORY_ISSUES: Dict[str, str] = {
    "root_rot_unknown": "अज्ञात जड़ गलन",
    "leaf_curl_rare": "दुर्लभ पत्ता मरोड़",
}

# ---- Display names for natural Devanagari prompting ----
_CROP_HI: Dict[str, str] = {
    "jeera": "जीरा", "isabgol": "ईसबगोल", "bajra": "बाजरी", "guar": "ग्वार",
    "moth": "मोठ", "moong": "मूंग", "sarson": "सरसों", "mehndi": "मेहंदी",
    "wheat": "गेहूं", "cotton": "कपास", "groundnut": "मूंगफली", "chana": "चणा",
    "saunf": "सौंप", "barley": "जौ", "soybean": "सोयाबीन", "coriander": "धनिया",
    "onion": "प्याज", "paddy": "धान", "watermelon": "मतीरा", "castor": "अरंडी",
    "til": "तिल", "taramira": "तारामीरा", "methi": "मेथी", "garlic": "लहसुन",
    "jowar": "ज्वार", "maize": "मक्का", "pomegranate": "अनार",
}

_MANDI_HI: Dict[str, str] = {
    "nagaur": "नागौर", "merta": "मेड़ता", "jodhpur": "जोधपुर", "bikaner": "बीकानेर",
    "nokha": "नोखा", "pali": "पाली", "barmer": "बाड़मेर", "sojat": "सोजत",
    "sri_ganganagar": "श्रीगंगानगर", "phalodi": "फलोदी", "jalore": "जालोर",
    "jaisalmer": "जैसलमेर", "ajmer": "अजमेर", "kota": "कोटा", "sikar": "सीकर",
    "churu": "चूरू", "hanumangarh": "हनुमानगढ़", "sumerpur": "सुमेरपुर",
    "sirohi": "सिरोही", "alwar": "अलवर", "jaipur": "जयपुर", "bhilwara": "भीलवाड़ा",
    "tonk": "टोंक", "jhunjhunu": "झुंझुनूं", "bharatpur": "भरतपुर", "bundi": "बूंदी",
    "baran": "बारां", "jhalawar": "झालावाड़", "dausa": "दौसा",
    "chittorgarh": "चित्तौड़गढ़", "didwana": "डीडवाना", "kuchaman": "कुचामन",
    "balotra": "बालोतरा", "osian": "ओसियां",
}

_SCHEME_HI: Dict[str, str] = {
    "pm_kisan": "पीएम-किसान योजना", "pmfby": "प्रधानमंत्री फसल बीमा योजना",
    "tarbandi": "राजस्थान तारबंदी योजना", "pm_kusum": "पीएम-कुसुम सोलर पंप योजना",
    "kcc": "किसान क्रेडिट कार्ड", "diggi_subsidy": "राजस्थान डिग्गी अनुदान योजना",
    "micro_irrigation": "फव्वारा अर ड्रिप सिंचाई सब्सिडी",
    "cm_kisan_raj": "राजस्थान मुख्यमंत्री किसान सम्मान निधि",
    "soil_health_card": "मृदा स्वास्थ्य कार्ड योजना",
    "raj_kisan_sathi": "राज किसान साथी पोर्टल",
    "pashudhan_bima": "पशुधन बीमा योजना",
    "farm_pond": "खेत तलाई (फार्म पौंड) अनुदान योजना",
    "gopal_credit_card": "गोपाल क्रेडिट कार्ड योजना",
    "pkvy": "परंपरागत कृषि विकास योजना",
    "kisan_kalyan_kosh": "राजस्थान कृषक कल्याण कोष",
    "polyhouse_subsidy": "राजस्थान पॉलीहाउस अनुदान योजना",
}

_ISSUE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "blight": ("चरमा", "झुलसा", "ब्लाइट", "ब्लइट", "धब्बा", "काली", "blight", "काला", "रोग"),
    "aphids": ("चेपा", "चेपो", "माहू", "मोयला", "aphid", "कीड़ा", "कीट"),
    "sowing_seed_rate": ("बुवाई", "बोवणो", "बोने", "बीज", "बीज़", "बीजो", "बीजों", "बीज दर", "बिरवाई", "बोवाई", "seed"),
    "wilt": ("उकठा", "विल्ट", "सुख", "सूख", "सूखण", "सूखा", "मुरझा", "मुरझाना", "wilt", "जड़"),
    "first_irrigation": ("पहली सिंचाई", "सिंचाई", "पाणी", "पानी", "irrigation", "सीआरआई"),
    "termites": ("दीमक", "उधई", "termite"),
    "frost_protection": ("पाळो", "पाळा", "पाला", "पाले", "ठंड", "सर्दी", "frost"),
    "downy_mildew": ("जोगिया", "हरित बाली", "डाउनी", "मिल्ड्यू", "पीला", "पीळो", "पीलापन", "mildew", "रोग"),
    "fertilizer": ("खाद", "यूरिया", "डीएपी", "उर्वरक", "dap", "urea", "fertilizer"),
    "yellow_mosaic": ("पीला", "पीळो", "पीलापन", "मोजेक", "चिट्का", "mosaic", "पत्ता"),
    "variety": ("किस्म", "किस्मों", "किस्में", "किस्मां", "बीज", "वैरायटी", "variety"),
    "harvest_timing": ("कटाई", "लाणी", "पक", "फली", "harvest"),
    "drip_irrigation": ("ड्रिप", "बूंद", "टपक", "सिंचाई", "drip"),
    "pink_bollworm": ("गुलाबी", "सुंडी", "लट", "कीड़ा", "bollworm", "टिंडा"),
    "weeds": ("खरपतवार", "निराई", "गुड़ाई", "घास", "weed"),
    "root_rot_unknown": ("जड़", "जड़ें", "गलन", "गल", "रोग", "rot"),
    "leaf_curl_rare": ("पत्ता", "मरोड़", "रोग", "curl"),
}

_SCHEME_EXTRA_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "pm_kisan": ("पीएम किसान", "पीएम-किसान", "पीएम किसान सम्मान निधि", "pm kisan", "pm-kisan", "pmkisan"),
    "pmfby": ("फसल बीमा", "प्रधानमंत्री फसल बीमा", "pmfby"),
    "tarbandi": ("तारबंदी", "खेत की बाड़", "खेत री बाड़", "tarbandi"),
    "pm_kusum": ("कुसुम", "सोलर पंप", "सौर पंप", "kusum"),
    "kcc": ("किसान क्रेडिट कार्ड", "केसीसी", "kcc"),
    "diggi_subsidy": ("डिग्गी", "diggi"),
    "micro_irrigation": ("फव्वारा", "ड्रिप", "स्प्रिंकलर", "सूक्ष्म सिंचाई", "सिंचाई सब्सिडी", "drip", "sprinkler"),
    "cm_kisan_raj": ("मुख्यमंत्री किसान", "सीएम किसान", "मुख्यमंत्री किसान सम्मान निधि", "cm kisan"),
    "soil_health_card": ("मृदा स्वास्थ्य", "मिट्टी जांच", "माटी जांच", "soil health"),
    "raj_kisan_sathi": ("राज किसान साथी", "राजकिसान", "raj kisan"),
    "pashudhan_bima": ("पशुधन बीमा", "पशु बीमा", "मंगला पशु", "गाय भैंस बीमा"),
    "farm_pond": ("खेत तलाई", "फार्म पौंड", "तालाब", "farm pond"),
    "gopal_credit_card": ("गोपाल क्रेडिट कार्ड", "गोपाल क्रेडिट", "गोपाल कार्ड", "डेयरी लोन", "gopal"),
    "pkvy": ("परंपरागत कृषि", "जैविक खेती", "ऑर्गेनिक", "pkvy"),
    "kisan_kalyan_kosh": ("कृषक कल्याण", "किसान कल्याण कोष", "kalyan kosh"),
    "polyhouse_subsidy": ("पॉलीहाउस", "ग्रीन हाउस", "polyhouse"),
    "kerala_rubber_subsidy": ("केरल रबर", "रबर सब्सिडी"),
    "assam_tea_bonus": ("असम चाय", "चाय बोनस"),
    "kashmir_saffron_grant": ("कश्मीर केसर", "केसर अनुदान"),
}

_EXTRA_CROP_INFLECTIONS: Dict[str, Tuple[str, ...]] = {
    "jeera": ("जीरा", "जीरो", "जीरे", "जीरै"),
    "chana": ("चणा", "चणे", "चणो", "चना", "चने"),
    "bajra": ("बाजरी", "बाजरा", "बाजरे", "बाजरो"),
    "sarson": ("सरसों", "सरसो", "रायड़ा", "रायड़ो"),
    "onion": ("प्याज", "कांदा", "कांदो", "कांदे"),
    "wheat": ("गेहूं", "गेहूँ", "गेहू", "कणक"),
    "groundnut": ("मूंगफली", "मूंगफळी"),
    "pomegranate": ("अनार", "अनारा"),
    "watermelon": ("मतीरा", "मतीरो", "मतीरे"),
}
_EXTRA_MANDI_INFLECTIONS: Dict[str, Tuple[str, ...]] = {
    "merta": ("मेड़ता", "मेड़ते", "मेरता", "मेडता"),
    "nagaur": ("नागौर", "नागोर"),
    "barmer": ("बाड़मेर", "बाडमेर"),
    "jalore": ("जालोर", "जालौर"),
    "bikaner": ("बीकानेर", "बिकानेर"),
    "jodhpur": ("जोधपुर", "जोदपुर"),
}

_YESTERDAY_MARKERS = ("कल", "काल", "काले", "बीते कल", "बीती रात", "पिछले दिन", "पाछले दिन", "yesterday")
_LAST_WEEK_MARKERS = ("पिछले हफ्ते", "पिछले सप्ताह", "पाछले हफ्ते", "पाछले सप्ताह", "बीते हफ्ते", "बीते सप्ताह", "पिछले 7 दिन", "पिछले सात दिन", "last week")
_FUTURE_WEEK_CONTRADICTIONS = ("अगले हफ्ते", "अगले सप्ताह", "आने वाले हफ्ते", "आने वाले सप्ताह", "आवण वाळा सप्ताह", "next week")
_PRICE_MAX_MARKERS = ("अधिकतम", "ऊपर", "ऊपरी", "सबसे ज्यादा", "ज्यादा", "मैक्स", "max", "highest", "ऊंचा", "ऊंचो")
_PRICE_MIN_MARKERS = ("न्यूनतम", "कम सूं कम", "कम से कम", "नीचे", "सबसे कम", "मिन", "min", "lowest", "नीचो")
_UNLABELLED_MINMAX_CUES = (
    "अधिकतम", "न्यूनतम", "मैक्स", "मिन", "highest", "lowest", "maximum", "minimum",
    "सबसे ज्यादा", "सबसे कम", "ऊपर", "ऊपरी", "नीचे", "ऊंचा", "ऊंचो", "नीचो",
)
_TODAY_CONTRADICTION_MARKERS = (
    "बीते कल", "पिछले दिन", "पाछले दिन", "पाछला दिन",
    "कल रो", "कल का", "कल के", "काल रो", "काल का", "काल के", "काल री", "काल रा",
    "yesterday",
)
_MSP_MARKERS = ("एमएसपी", "एम एस पी", "msp", "समर्थन मूल्य", "न्यूनतम समर्थन", "सरकारी भाव", "सरकारी रेट", "सरकारी खरीद")
_EXPLICIT_WEATHER_HAZARD_WORDS = (
    "बारिश", "बारिशां", "बारिशों", "मेह", "बरसात", "बूंदाबांदी", "पाळो", "पाळा", "पाला", "पाले", "शीतलहर",
    "ठंड", "ठंडी", "सर्दी", "हवा", "हवावां", "हवाएं", "तेज हवा", "पवन",
    "कोहरा", "कोहरो", "धुंध", "धुन्ध", "आंधी", "आंधियां", "तूफान", "धूलभरी", "ओळा", "ओला",
    "ओलावृष्टि", "ओले", "मावठ", "मावट", "चेतावनी", "अलर्ट", "rain", "frost", "fog", "hail", "storm", "wind", "alert",
)
_WEATHER_HAZARD_PREFIXES = ("बारिश", "हवा", "आंधी", "ठंड", "कोहर", "ओला", "मावठ", "मावट")
_DAY_NUM_WORDS = {
    2: ("2", "दो"),
    3: ("3", "तीन"),
    5: ("5", "पांच", "पाँच"),
    7: ("7", "सात", "सप्ताह", "हफ्ता", "हफ्ते"),
}
_SPOKEN_QTY_WORDS: Dict[int, Tuple[str, ...]] = {
    4: ("4", "चार"),
    6: ("6", "छह", "छ"),
    8: ("8", "आठ"),
    10: ("10", "दस"),
    12: ("12", "बारह"),
    15: ("15", "पंद्रह", "पन्द्रह"),
    18: ("18", "अठारह"),
    20: ("20", "बीस"),
    25: ("25", "पच्चीस"),
    30: ("30", "तीस"),
}
_WEATHER_EVENT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "rain": ("बारिश", "मेह", "बरसात", "बूंदाबांदी", "पानी", "पाणी", "rain"),
    "frost": ("पाळो", "पाळा", "पाला", "पाले", "ठंड", "सर्दी", "शीतलहर", "frost"),
    "fog": ("कोहरा", "कोहरो", "धुंध", "धुन्ध", "fog"),
    "wind": ("हवा", "तेज हवा", "आंधी", "पवन", "wind"),
    "dust_storm": ("आंधी", "धूल", "तूफान", "धूलभरी", "storm"),
    "alert": ("चेतावनी", "अलर्ट", "alert", "खतरा", "चेतावण", "मौसम खराब"),
    "hail": ("ओळा", "ओला", "ओलावृष्टि", "ओले", "hail"),
    "mavath_rain": ("मावठ", "मावट", "बारिश", "मेह", "बरसात"),
}
_WEATHER_DAY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "tomorrow": ("कल", "काल", "काले", "आवण वाळा", "अगले", "tomorrow"),
    "tonight": ("रात", "आज रात", "रात्रि", "tonight"),
    "today": ("आज", "अबे", "इण टेम", "अभी", "today", "मौसम"),
}
_SCHEME_QUERY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "status_check": ("स्टेटस", "चेक", "जांच", "किस्त", "लिस्ट", "status"),
    "installment_amount": ("किस्त", "रकम", "पैसा", "कितना", "कतरो", "रुपया", "रुपये"),
    "ekyc": ("केवाईसी", "ई-केवाईसी", "ई केवाईसी", "ekyc", "kyc"),
    "aadhaar_seeding": ("आधार", "लिंक", "सीडिंग", "बैंक", "खाता", "dbt"),
    "land_verification": ("जमाबंदी", "खसरा", "भूमि", "जमीन", "सत्यापन", "पटवारी"),
    "claim_process": ("क्लेम", "दावा", "नुकसान", "मुआवजा", "प्रक्रिया", "तरीका", "तरीको"),
    "deadline_hours": ("घंटा", "घंटे", "समय", "सीमा", "कित्ता", "कितने", "सूचना", "दिन"),
    "premium_rabi": ("रबी", "प्रीमियम", "किस्त", "परसेंट", "प्रतिशत"),
    "premium_kharif": ("खरीफ", "प्रीमियम", "किस्त", "परसेंट", "प्रतिशत"),
    "premium_commercial": ("व्यावसायिक", "बागवानी", "कमर्शियल", "प्रीमियम", "परसेंट", "प्रतिशत"),
    "helpline": ("हेल्पलाइन", "नंबर", "टोल फ्री", "कॉल", "फोन", "helpline"),
    "subsidy": ("सब्सिडी", "अनुदान", "छूट", "सहायता", "मदद", "subsidy"),
    "eligibility": ("पात्रता", "पात्र", "नियम", "शर्त", "कौन", "जमीन", "हेक्टेयर"),
    "apply": ("आवेदन", "फॉर्म", "ऑनलाइन", "रजिस्ट्रेशन", "कैसे", "कठै", "कहां", "apply"),
    "farmer_share": ("किसान", "हिस्सा", "खर्च", "देना", "देणो", "पैसे", "पैसा"),
    "documents": ("कागज", "कागजात", "दस्तावेज", "डॉक्यूमेंट", "document"),
    "interest_rate": ("ब्याज", "दर", "परसेंट", "प्रतिशत", "interest"),
    "subvention": ("छूट", "ब्याज", "सब्सिडी", "समय", "चुका"),
    "amount": ("रकम", "सालाना", "पैसा", "कितना", "कतरो", "रुपया"),
    "where": ("कहां", "कठै", "केंद्र", "जांच", "लैब", "प्रयोगशाला"),
    "fee": ("शुल्क", "फीस", "पैसा", "खर्च", "फ्री", "मुफ्त"),
    "machinery_subsidy": ("यंत्र", "मशीन", "ट्रैक्टर", "अनुदान", "सब्सिडी"),
    "loan_limit": ("लोन", "कर्ज", "सीमा", "रकम", "कितना", "कतरो"),
    "assistance": ("सहायता", "अनुदान", "सब्सिडी", "पैसा", "रकम", "मदद"),
    "support": ("मदद", "सहायता", "लाभ", "फायदा", "जानकारी"),
}


def _build_reverse_aliases(
    alias_map: Dict[str, str],
    hi_map: Dict[str, str],
    extra_unknown: Dict[str, str],
    extra_inflections: Optional[Dict[str, Tuple[str, ...]]] = None,
) -> Dict[str, Tuple[str, ...]]:
    rev: Dict[str, Set[str]] = defaultdict(set)
    for surface, canon in alias_map.items():
        s_norm = normalize_devanagari(surface)
        if s_norm:
            rev[canon].add(s_norm)
    for canon, hi in hi_map.items():
        h_norm = normalize_devanagari(hi)
        if h_norm:
            rev[canon].add(h_norm)
    for canon, hi in extra_unknown.items():
        rev[canon].add(normalize_devanagari(canon))
        rev[canon].add(normalize_devanagari(hi))
    if extra_inflections:
        for canon, forms in extra_inflections.items():
            for form in forms:
                f_norm = normalize_devanagari(form)
                if f_norm:
                    rev[canon].add(f_norm)
    return {k: tuple(sorted(v)) for k, v in rev.items()}


_CROP_SURFACES = _build_reverse_aliases(CROP_ALIASES, _CROP_HI, _UNKNOWN_CROPS, _EXTRA_CROP_INFLECTIONS)
_MANDI_SURFACES = _build_reverse_aliases(MANDI_ALIASES, _MANDI_HI, _UNKNOWN_MANDIS, _EXTRA_MANDI_INFLECTIONS)
_SCHEME_SURFACES: Dict[str, Tuple[str, ...]] = {}
for _s_id in set(SCHEME_TABLE.keys()) | set(_UNKNOWN_SCHEMES.keys()):
    _vals: Set[str] = {normalize_devanagari(_s_id)}
    if _s_id in _SCHEME_HI:
        _vals.add(normalize_devanagari(_SCHEME_HI[_s_id]))
    if _s_id in _UNKNOWN_SCHEMES:
        _vals.add(normalize_devanagari(_UNKNOWN_SCHEMES[_s_id]))
    for _kw in _SCHEME_EXTRA_KEYWORDS.get(_s_id, ()):
        _vals.add(normalize_devanagari(_kw))
    for _surf, _can in SCHEME_ALIASES.items():
        if _can == _s_id:
            _vals.add(normalize_devanagari(_surf))
    _SCHEME_SURFACES[_s_id] = tuple(sorted(v for v in _vals if v))


def _surface_in_text(norm_text: str, surfaces: Sequence[str]) -> bool:
    """Strict whole-token / whole-phrase match (no dangerous `surf[:-1]` substring slicing!)."""
    padded = f" {norm_text} "
    for surf in surfaces:
        if not surf:
            continue
        if f" {surf} " in padded:
            return True
    return False


def _surface_recoverable_in_noisy(norm_noisy: str, surfaces: Sequence[str]) -> bool:
    """
    Verify target entity survives in `noisy_asr` via whole-token match, space-stripped compound
    split (`जी रा` -> `जीरा`), OR bounded token/bigram Levenshtein similarity >= 0.55.
    """
    if _surface_in_text(norm_noisy, surfaces):
        return True
    compact_noisy = norm_noisy.replace(" ", "")
    tokens = norm_noisy.split()
    spans = list(tokens) + [f"{tokens[i]}{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for surf in surfaces:
        s_comp = surf.replace(" ", "")
        if not s_comp:
            continue
        if len(s_comp) >= 3 and s_comp in compact_noisy:
            return True
        if len(s_comp) < 2:
            continue
        for sp in spans:
            if abs(len(sp) - len(s_comp)) > max(3, len(s_comp) // 2):
                continue
            dist = levenshtein_ops(list(s_comp), list(sp))[0]
            sim = 1.0 - dist / float(max(len(s_comp), len(sp)))
            if sim >= 0.55:
                return True
    return False


def _detect_known_entities(norm_text: str, surface_map: Dict[str, Tuple[str, ...]]) -> Set[str]:
    """Longest-match whole-token/whole-phrase entity detection (prevents competing shorter matches)."""
    padded = f" {norm_text} "
    matches: List[Tuple[int, int, str]] = []
    for canon, surfaces in surface_map.items():
        for surf in surfaces:
            if not surf:
                continue
            needle = f" {surf} "
            start = 0
            while True:
                pos = padded.find(needle, start)
                if pos == -1:
                    break
                matches.append((pos, pos + len(surf), canon))
                start = pos + 1
    # Sort longest span first and discard strictly nested competing matches
    matches.sort(key=lambda m: (-(m[1] - m[0]), m[0]))
    accepted_spans: List[Tuple[int, int, str]] = []
    for s, e, canon in matches:
        if any(as_ <= s and e <= ae and ac != canon for as_, ae, ac in accepted_spans):
            continue
        accepted_spans.append((s, e, canon))
    return {canon for _, _, canon in accepted_spans}


def _devanagari_char_class(ch: str) -> Optional[str]:
    """Group Devanagari codepoints so consonants only substitute for consonants and matras for matras."""
    cp = ord(ch)
    if (0x0915 <= cp <= 0x0939) or (0x0958 <= cp <= 0x095F):
        return "consonant"
    if 0x093E <= cp <= 0x094C:
        return "matra"
    if 0x0905 <= cp <= 0x0914:
        return "vowel"
    return None


def _align_char_substitutions(ref: str, hyp: str) -> List[Tuple[str, str]]:
    """Extract aligned single-character Devanagari substitutions preserving consonant/matra class."""
    r = normalize_devanagari(ref).replace(" ", "")
    h = normalize_devanagari(hyp).replace(" ", "")
    if not r or not h or len(r) > 120 or len(h) > 120:
        return []
    m, n = len(r), len(h)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ri = r[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    subs: List[Tuple[str, str]] = []
    i, j = m, n
    while i > 0 and j > 0:
        if r[i - 1] == h[j - 1]:
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            cls_r = _devanagari_char_class(r[i - 1])
            cls_h = _devanagari_char_class(h[j - 1])
            if cls_r is not None and cls_r == cls_h:
                subs.append((r[i - 1], h[j - 1]))
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return subs


class RealASRErrorModel:
    """
    Empirical Whisper Marwari ASR noise profile learned strictly from Phase P1 validation
    error pairs (`partition == "validation"`, `allow_p2_noise is True`).
    """

    def __init__(
        self,
        exemplars: Sequence[Dict[str, str]],
        char_confusions: Dict[str, List[Tuple[str, int]]],
        stats: Dict[str, Any],
    ) -> None:
        self.exemplars = list(exemplars)
        self.char_confusions = char_confusions
        self.stats = stats

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: Path | str,
        prefer_language: str = "Marwari",
        max_align_rows: int = 800,
        source_revision: Optional[str] = None,
    ) -> "RealASRErrorModel":
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"Held-out validation ASR error JSONL not found: {path}")

        rows: List[Dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                # Hard zero-leakage provenance gate: never allow test rows into P2 noise!
                if rec.get("partition") != "validation" or rec.get("allow_p2_noise") is not True:
                    raise ValueError(
                        f"Refusing non-validation ASR error row at {path}:{line_num} "
                        f"(partition={rec.get('partition')!r}, allow_p2_noise={rec.get('allow_p2_noise')!r}). "
                        "Only Phase P1 validation error pairs may feed Phase P2."
                    )
                rows.append(rec)

        if not rows:
            raise ValueError(f"No rows found in validation ASR error JSONL: {path}")

        preferred = [r for r in rows if r.get("language") == prefer_language]
        pool = preferred if preferred else rows

        total_words = sum(max(0, int(r.get("ref_words", 0))) for r in pool)
        total_subs = sum(max(0, int(r.get("subs", 0))) for r in pool)
        total_dels = sum(max(0, int(r.get("dels", 0))) for r in pool)
        total_ins = sum(max(0, int(r.get("ins", 0))) for r in pool)
        mean_cer = sum(float(r.get("cer", 0.0)) for r in pool) / max(1, len(pool))

        exemplars: List[Dict[str, str]] = []
        conf_counts: Dict[str, Counter[str]] = defaultdict(Counter)

        for idx, rec in enumerate(pool):
            ref = str(rec.get("clean_ref", "")).strip()
            hyp = str(rec.get("whisper_hyp", "")).strip()
            if not ref or not hyp:
                continue
            cer = float(rec.get("cer", 0.0))
            if 0.06 <= cer <= 0.45 and 4 <= len(ref.split()) <= 22:
                exemplars.append({"clean_ref": ref, "whisper_hyp": hyp})
            if idx < max_align_rows and ref != hyp:
                for src_ch, dst_ch in _align_char_substitutions(ref, hyp):
                    conf_counts[src_ch][dst_ch] += 1

        char_confusions: Dict[str, List[Tuple[str, int]]] = {}
        for ch, ctr in conf_counts.items():
            top = [(c, cnt) for c, cnt in ctr.most_common(5) if cnt >= 2]
            if top:
                char_confusions[ch] = top

        stats: Dict[str, Any] = {
            "source_rows_total": len(rows),
            "source_rows_used": len(pool),
            "language_filter": prefer_language if preferred else "all",
            "exemplars_available": len(exemplars),
            "learned_char_confusion_keys": len(char_confusions),
            "empirical_wer": round((total_subs + total_dels + total_ins) / max(1, total_words), 4),
            "empirical_mean_cer": round(mean_cer, 4),
            "empirical_sub_share": round(
                total_subs / max(1, total_subs + total_dels + total_ins), 4
            ),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        }
        if source_revision:
            stats["source_revision"] = source_revision
        return cls(exemplars=exemplars, char_confusions=char_confusions, stats=stats)

    @classmethod
    def default_fallback(cls) -> "RealASRErrorModel":
        """Built-in fallback profile for offline unit tests without local HF cache."""
        exemplars = [
            {
                "clean_ref": "एक साइड में सब्जी तोल रयो है",
                "whisper_hyp": "एक साइड में सब्जी दोल रियो है",
            },
            {
                "clean_ref": "अथे एक सुखो पेड़ नजर आ रखे है",
                "whisper_hyp": "अठे एक सुखो पेड़ नजर आ राख्यो है",
            },
            {
                "clean_ref": "यह आदमी केमिस्ट की दुकान पर गया है",
                "whisper_hyp": "यह आदमी खेमिस्ट की दुकान पे गया है",
            },
        ]
        conf = {k: [(v, 1) for v in vs] for k, vs in _FALLBACK_CHAR_CONFUSIONS.items()}
        return cls(
            exemplars=exemplars,
            char_confusions=conf,
            stats={"source_rows_total": 0, "empirical_mean_cer": 0.20, "fallback": True},
        )

    def sample_exemplars(self, k: int, rng: random.Random) -> List[Dict[str, str]]:
        if not self.exemplars:
            return []
        if len(self.exemplars) <= k:
            return list(self.exemplars)
        return rng.sample(self.exemplars, k)

    def corrupt_query(
        self,
        clean_text: str,
        rng: random.Random,
        target_char_rate: float = 0.14,
    ) -> str:
        """
        Apply hybrid Marwari Whisper-like Devanagari noise (compound splits + phonetic/matra
        substitutions learned from P1 validation errors + punctuation drop) while preserving
        numeric tokens and preventing entity-to-wrong-entity collisions.
        """
        text = re.sub(r"[?।,.!]", "", clean_text).strip()
        words = text.split()
        if not words:
            return clean_text

        clean_norm = normalize_devanagari(clean_text)
        clean_crops = _detect_known_entities(clean_norm, _CROP_SURFACES)
        clean_mandis = _detect_known_entities(clean_norm, _MANDI_SURFACES)

        for _retry in range(4):
            out_words: List[str] = []
            changed = False
            for word in words:
                # Never corrupt pure numeric tokens (preserve farmer quantities)
                if any(ch.isdigit() or ("\u0966" <= ch <= "\u096f") for ch in word):
                    out_words.append(word)
                    continue
                if word in _MARWARI_COMPOUND_SPLITS and rng.random() < 0.45:
                    out_words.append(_MARWARI_COMPOUND_SPLITS[word])
                    changed = True
                    continue

                chars = list(word)
                for idx, ch in enumerate(chars):
                    if rng.random() >= target_char_rate:
                        continue
                    if ch in self.char_confusions:
                        choices, weights = zip(*self.char_confusions[ch])
                        chars[idx] = rng.choices(choices, weights=weights, k=1)[0]
                        changed = True
                    elif ch in _FALLBACK_CHAR_CONFUSIONS:
                        chars[idx] = rng.choice(_FALLBACK_CHAR_CONFUSIONS[ch])
                        changed = True
                out_words.append("".join(chars))

            corrupted = re.sub(r"\s+", " ", " ".join(out_words)).strip()

            # Guarantee at least one realistic edit if random rolls skipped all
            if not changed or normalize_devanagari(corrupted) == clean_norm:
                chars = list(corrupted)
                for idx, ch in enumerate(chars):
                    if ch in _FALLBACK_CHAR_CONFUSIONS:
                        chars[idx] = _FALLBACK_CHAR_CONFUSIONS[ch][0]
                        break
                corrupted = "".join(chars)
                if normalize_devanagari(corrupted) == clean_norm and len(words) > 1:
                    corrupted = " ".join(words[:-1]) + words[-1]

            c_n = normalize_devanagari(corrupted)
            new_crops = _detect_known_entities(c_n, _CROP_SURFACES) - clean_crops
            new_mandis = _detect_known_entities(c_n, _MANDI_SURFACES) - clean_mandis
            if not new_crops and not new_mandis:
                return corrupted
        return corrupted


# ---- Zero Gold-Set Contamination Guard ----

def _gold_canonical_norm(text: str) -> str:
    """Normalize Devanagari + digits + common agri/scheme code-mixed spellings for leakage checks."""
    t = normalize_devanagari(text).translate(_DEVANAGARI_DIGITS)
    replacements = (
        ("एमएसपी", "msp"),
        ("पीएम किसान", "pmkisan"),
        ("पीएम-किसान", "pmkisan"),
        ("pm kisan", "pmkisan"),
        ("ई केवाईसी", "ekyc"),
        ("e kyc", "ekyc"),
    )
    for src, dst in replacements:
        t = t.replace(src, dst)
    return re.sub(r"\s+", " ", t).strip()


def _char_ngrams(text: str, n: int = 4) -> Set[str]:
    compact = text.replace(" ", "")
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _detect_entities_for_leakage(norm: str) -> Set[str]:
    """Detect entities across both token boundaries and space-stripped compound splits (e.g. `ना गोर`)."""
    compact = norm.replace(" ", "")
    ents: Set[str] = set()
    for prefix, smap in (("c", _CROP_SURFACES), ("m", _MANDI_SURFACES), ("s", _SCHEME_SURFACES)):
        for canon in _detect_known_entities(norm, smap):
            ents.add(f"{prefix}:{canon}")
        for canon, surfaces in smap.items():
            tag = f"{prefix}:{canon}"
            if tag in ents:
                continue
            for surf in surfaces:
                s_c = surf.replace(" ", "")
                if len(s_c) >= 4 and any("\u0900" <= ch <= "\u097F" for ch in s_c) and s_c in compact:
                    ents.add(tag)
                    break
    return ents


class GoldLeakageGuard:
    """
    Blocks any synthetic query overlapping any of the 100 distinct held-out Gold Eval prompts
    using exact match, substring match, space-stripped char 4-gram Jaccard, fast char-edit
    similarity (catches compound-split ASR paraphrases), and entity-aware word Jaccard.
    """

    def __init__(
        self,
        gold_prompts: Sequence[str],
        jaccard_threshold: float = 0.65,
        same_entity_jaccard_threshold: float = 0.50,
        diff_entity_jaccard_threshold: float = 0.85,
        char_ngram_threshold: float = 0.72,
        same_entity_char_ngram_threshold: float = 0.55,
        min_distinct_prompts: int = 1,
    ) -> None:
        self.jaccard_threshold = jaccard_threshold
        self.same_entity_jaccard_threshold = same_entity_jaccard_threshold
        self.diff_entity_jaccard_threshold = diff_entity_jaccard_threshold
        self.char_ngram_threshold = char_ngram_threshold
        self.same_entity_char_ngram_threshold = same_entity_char_ngram_threshold

        self.norm_prompts: List[str] = []
        self.compact_prompts: List[str] = []
        self.token_sets: List[Set[str]] = []
        self.ngram3_sets: List[Set[str]] = []
        self.ngram_sets: List[Set[str]] = []
        self.entity_sets: List[Set[str]] = []
        seen: Set[str] = set()

        for text in gold_prompts:
            norm = _gold_canonical_norm(text)
            if not norm:
                raise ValueError(f"Encountered empty Gold prompt after normalization: {text!r}")
            if norm in seen:
                raise ValueError(f"Duplicate Gold prompt detected after normalization: {norm!r}")
            seen.add(norm)
            self.norm_prompts.append(norm)
            self.compact_prompts.append(norm.replace(" ", ""))
            self.token_sets.append(set(norm.split()))
            self.ngram3_sets.append(_char_ngrams(norm, 3))
            self.ngram_sets.append(_char_ngrams(norm, 4))
            self.entity_sets.append(_detect_entities_for_leakage(norm))

        if len(self.norm_prompts) < min_distinct_prompts:
            raise ValueError(
                f"Expected at least {min_distinct_prompts} distinct non-empty Gold prompts, "
                f"got {len(self.norm_prompts)}"
            )

    @classmethod
    def from_jsonl(cls, jsonl_path: Path | str = DEFAULT_GOLD_JSONL) -> "GoldLeakageGuard":
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"Gold eval prompts JSONL not found: {path}")
        prompts: List[str] = []
        gold_slot_tuples: Set[Tuple[str, str]] = set()
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                prompts.append(str(rec["transcript_marwari"]))
                if "intent" in rec and isinstance(rec.get("expected_slots"), dict):
                    gold_slot_tuples.add(
                        (
                            str(rec["intent"]),
                            json.dumps(rec["expected_slots"], sort_keys=True, ensure_ascii=False),
                        )
                    )
        if len(prompts) < 100:
            raise ValueError(f"Expected 100 gold prompts in {path}, found {len(prompts)}")
        guard = cls(prompts, min_distinct_prompts=100)
        guard.gold_slot_tuples = gold_slot_tuples
        return guard

    def check(self, text: str) -> Tuple[bool, Optional[str]]:
        """Return `(is_contaminated, reason)`."""
        norm = _gold_canonical_norm(text)
        if not norm:
            return True, "empty_after_norm"
        compact = norm.replace(" ", "")
        tokens = set(norm.split())
        ng3 = _char_ngrams(norm, 3)
        ng4 = _char_ngrams(norm, 4)
        compact_len = len(compact)
        cand_ents = _detect_entities_for_leakage(norm)

        for g_norm, g_compact, g_tokens, g_ng3, g_ng4, g_ents in zip(
            self.norm_prompts,
            self.compact_prompts,
            self.token_sets,
            self.ngram3_sets,
            self.ngram_sets,
            self.entity_sets,
        ):
            if norm == g_norm or (compact_len >= 10 and compact == g_compact):
                return True, f"exact_gold_match:{g_norm[:40]}"
            if len(norm) >= 10 and (norm in g_norm or g_norm in norm):
                return True, f"substring_gold_match:{g_norm[:40]}"

            same_entities = bool(cand_ents and g_ents and cand_ents == g_ents)
            diff_entities = bool(cand_ents and g_ents and cand_ents.isdisjoint(g_ents))

            if compact_len >= 12 and ng4 and g_ng4:
                char_j = len(ng4 & g_ng4) / float(len(ng4 | g_ng4))
                c_thresh = (
                    self.same_entity_char_ngram_threshold
                    if same_entities
                    else (0.85 if diff_entities else self.char_ngram_threshold)
                )
                if char_j >= c_thresh:
                    return True, f"char4_jaccard={char_j:.2f}:{g_norm[:40]}"

            # Fast pre-filter before running space-stripped char Levenshtein similarity
            if compact_len >= 12 and ng3 and g_ng3:
                ng3_j = len(ng3 & g_ng3) / float(len(ng3 | g_ng3))
                if ng3_j >= 0.45:
                    dist = levenshtein_ops(list(g_compact), list(compact))[0]
                    char_sim = 1.0 - (dist / float(max(len(g_compact), compact_len)))
                    sim_thresh = 0.78 if same_entities else (0.90 if diff_entities else 0.85)
                    if char_sim >= sim_thresh:
                        return True, f"char_sim={char_sim:.2f}:{g_norm[:40]}"

            if tokens and g_tokens:
                jaccard = len(tokens & g_tokens) / float(len(tokens | g_tokens))
                if same_entities:
                    w_thresh = self.same_entity_jaccard_threshold
                elif diff_entities:
                    w_thresh = self.diff_entity_jaccard_threshold
                else:
                    w_thresh = self.jaccard_threshold
                if jaccard >= w_thresh:
                    return True, f"jaccard={jaccard:.2f}:{g_norm[:40]}"
        return False, None


# ---- Scenario Blueprint Generation & Disjoint Split Partitioning ----

@dataclass
class ScenarioBlueprint:
    scenario_id: str
    split: str  # "train" | "val" | "synth_test"
    scenario_group: str
    intent: str
    difficulty: str
    tool_call: Dict[str, Any]
    tool_result: Optional[Dict[str, Any]]
    prompt_hint: str


def _allocate_counts(total: int) -> Dict[str, int]:
    """Largest-remainder proportional allocation across the 6 locked intents (exact sum == total)."""
    if total <= 0:
        return {intent: 0 for intent in INTENT_WEIGHTS}
    items = list(INTENT_WEIGHTS.items())
    exact = [(intent, total * weight) for intent, weight in items]
    counts = {intent: int(math.floor(val)) for intent, val in exact}
    # Ensure every intent gets at least 1 row when total >= len(items)
    if total >= len(items):
        for intent, _ in items:
            if counts[intent] == 0:
                counts[intent] = 1
    diff = total - sum(counts.values())
    if diff > 0:
        remainders = sorted(
            exact,
            key=lambda kv: (kv[1] - math.floor(kv[1]), INTENT_WEIGHTS[kv[0]]),
            reverse=True,
        )
        for i in range(diff):
            counts[remainders[i % len(remainders)][0]] += 1
    elif diff < 0:
        # Trim excess from highest-count intents while keeping >= 1 if total >= len(items)
        for _ in range(-diff):
            donor = max(counts.items(), key=lambda kv: kv[1])[0]
            counts[donor] -= 1
    return counts


class DisjointSplitPartitioner:
    """
    Deterministic, persistent split-group ownership across all generation rounds.

    Pre-partitions high-cardinality `(crop, mandi)` pairs (918 total) and `(district, event)`
    pairs (256 total) into strictly disjoint `val`, `synth_test`, and `train` pools so Round 1..N
    can never leak a scenario group between any pair of splits.
    """

    def __init__(self, seed: int = 42) -> None:
        rng = random.Random(seed)
        all_crops = sorted(BASE_CROP_PRICES.keys())
        all_mandis = sorted(MANDI_OFFSETS.keys())
        all_districts = sorted(WEATHER_TABLE.keys())

        mandi_pairs = [(c, m) for c in all_crops for m in all_mandis]
        rng.shuffle(mandi_pairs)
        self.mandi_pairs: Dict[str, List[Tuple[str, str]]] = {
            "val": mandi_pairs[:110],
            "synth_test": mandi_pairs[110:220],
            "train": mandi_pairs[220:],
        }

        weather_pairs = [(d, ev) for d in all_districts for ev in _WEATHER_EVENTS]
        rng.shuffle(weather_pairs)
        self.weather_pairs: Dict[str, List[Tuple[str, str]]] = {
            "val": weather_pairs[:35],
            "synth_test": weather_pairs[35:70],
            "train": weather_pairs[70:],
        }

        # Disjoint district pool for event-omitted ("general") weather queries (fixes Codex B3!)
        general_dists = list(all_districts)
        rng.shuffle(general_dists)
        self.weather_general_districts: Dict[str, List[str]] = {
            "val": general_dists[:5],
            "synth_test": general_dists[5:10],
            "train": general_dists[10:],
        }

        # Dynamic ownership registry for compound groups (compare_mandi, multi_crop, not_found)
        self.group_owner: Dict[str, str] = {}
        for sp, pairs in self.mandi_pairs.items():
            for c, m in pairs:
                self.group_owner[f"mandi_pair_{c}_{m}"] = sp
        for sp, pairs in self.weather_pairs.items():
            for d, ev in pairs:
                self.group_owner[f"weather_{d}_{ev}"] = sp
        for sp, dists in self.weather_general_districts.items():
            for d in dists:
                self.group_owner[f"weather_{d}_general"] = sp

    def register_existing(self, split_name: str, intent: str, group: str) -> None:
        if intent not in DISJOINT_GROUP_INTENTS:
            return
        existing = self.group_owner.get(group)
        if existing is not None and existing != split_name:
            raise RuntimeError(
                f"Resume state violated disjoint scenario_group {group!r}: "
                f"owned by {existing!r}, found in {split_name!r}"
            )
        self.group_owner[group] = split_name

    def claim_group(self, split_name: str, intent: str, group: str) -> bool:
        if intent not in DISJOINT_GROUP_INTENTS:
            return True
        owner = self.group_owner.get(group)
        if owner is not None and owner != split_name:
            return False
        self.group_owner[group] = split_name
        return True


def _build_scenario_for_intent(
    intent: str,
    split_name: str,
    partitioner: DisjointSplitPartitioner,
    rng: random.Random,
    allow_not_found: bool = True,
    phrasing_profile: str = "v1",
) -> Tuple[str, str, Dict[str, Any], str]:
    """Return `(scenario_group, difficulty, tool_call, prompt_hint)` respecting split partitions."""
    all_crops = sorted(BASE_CROP_PRICES.keys())
    all_mandis = sorted(MANDI_OFFSETS.keys())
    all_schemes = sorted(SCHEME_TABLE.keys())
    all_advisories = sorted(ADVISORY_TABLE.keys())
    is_v2 = phrasing_profile == "v2"

    if intent == "mandi_price":
        difficulty = rng.choices(
            ["clean_core", "dialect_heavy", "numeral_heavy", "code_mixed"],
            weights=[0.35, 0.30, 0.20, 0.15],
            k=1,
        )[0]
        if allow_not_found and rng.random() < 0.06:
            # Cover BOTH unknown crops and unknown mandis using canonical ASCII IDs
            for _ in range(30):
                if rng.random() < 0.55:
                    bad_crop_id = rng.choice(sorted(_UNKNOWN_CROPS.keys()))
                    bad_crop_hi = _UNKNOWN_CROPS[bad_crop_id]
                    mandi = rng.choice(all_mandis)
                    group = f"mandi_notfound_crop_{bad_crop_id}_{mandi}"
                    if partitioner.claim_group(split_name, intent, group):
                        call = {"intent": "mandi_price", "crop": bad_crop_id, "mandi": mandi, "day": "today"}
                        return (
                            group,
                            difficulty,
                            call,
                            f"Ask today's price of {bad_crop_hi} in {_MANDI_HI[mandi]} mandi (tool_result is not_found -> reply honestly that rate is unavailable; do NOT include any digits or invent any price).",
                        )
                else:
                    bad_mandi_id = rng.choice(sorted(_UNKNOWN_MANDIS.keys()))
                    bad_mandi_hi = _UNKNOWN_MANDIS[bad_mandi_id]
                    crop = rng.choice(all_crops)
                    group = f"mandi_notfound_mandi_{crop}_{bad_mandi_id}"
                    if partitioner.claim_group(split_name, intent, group):
                        call = {"intent": "mandi_price", "crop": crop, "mandi": bad_mandi_id, "day": "today"}
                        return (
                            group,
                            difficulty,
                            call,
                            f"Ask today's price of {_CROP_HI[crop]} in {bad_mandi_hi} mandi (tool_result is not_found -> reply honestly that rate is unavailable; do NOT include any digits).",
                        )

        if is_v2:
            style = rng.choices(
                ["single", "compare_mandi", "multi_crop", "quantity", "msp", "last_week", "min_max"],
                weights=[0.30, 0.14, 0.12, 0.12, 0.10, 0.12, 0.10],
                k=1,
            )[0]
        else:
            style = rng.choices(
                ["single", "compare_mandi", "multi_crop", "quantity", "msp"],
                weights=[0.45, 0.15, 0.15, 0.15, 0.10],
                k=1,
            )[0]
        day = rng.choice(["today", "today", "today", "yesterday"])

        if style == "compare_mandi":
            # Codex B2 / Claude M7: BOTH constituent (crop, mandi) pairs MUST belong to split_name!
            by_crop: Dict[str, List[str]] = defaultdict(list)
            for c_p, m_p in partitioner.mandi_pairs[split_name]:
                by_crop[c_p].append(m_p)
            eligible_crops = [c_p for c_p, ms in by_crop.items() if len(ms) >= 2]
            if eligible_crops:
                crop = rng.choice(eligible_crops)
                mandi, mandi2 = rng.sample(by_crop[crop], 2)
                group = f"mandi_cmp_{crop}_{min(mandi, mandi2)}_{max(mandi, mandi2)}"
                if partitioner.claim_group(split_name, intent, group):
                    call = {"intent": "mandi_price", "crop": crop, "mandi": f"{mandi},{mandi2}", "day": day}
                    hint = f"Compare {_CROP_HI[crop]} rate between {_MANDI_HI[mandi]} and {_MANDI_HI[mandi2]} mandi ({day})."
                    return group, difficulty, call, hint

        if style == "multi_crop":
            # Codex B2 / Claude M7: BOTH constituent (crop, mandi) pairs MUST belong to split_name!
            by_mandi: Dict[str, List[str]] = defaultdict(list)
            for c_p, m_p in partitioner.mandi_pairs[split_name]:
                by_mandi[m_p].append(c_p)
            eligible_mandis = [m_p for m_p, cs in by_mandi.items() if len(cs) >= 2]
            if eligible_mandis:
                mandi = rng.choice(eligible_mandis)
                crop, crop2 = rng.sample(by_mandi[mandi], 2)
                group = f"mandi_multi_{min(crop, crop2)}_{max(crop, crop2)}_{mandi}"
                if partitioner.claim_group(split_name, intent, group):
                    call = {"intent": "mandi_price", "crop": f"{crop},{crop2}", "mandi": mandi, "day": day}
                    hint = f"Ask rates of both {_CROP_HI[crop]} and {_CROP_HI[crop2]} in {_MANDI_HI[mandi]} mandi ({day})."
                    return group, difficulty, call, hint

        # Single / quantity / msp / last_week / min_max ALL share canonical `mandi_pair_{crop}_{mandi}`!
        if style == "msp":
            msp_pairs = [
                (c, m) for c, m in partitioner.mandi_pairs[split_name]
                if BASE_CROP_PRICES[c]["msp"] is not None
            ]
            if msp_pairs:
                crop, mandi = rng.choice(msp_pairs)
                group = f"mandi_pair_{crop}_{mandi}"
                call = {
                    "intent": "mandi_price",
                    "crop": crop,
                    "mandi": mandi,
                    "day": "today",
                    "price_type": "msp",
                }
                hint = f"Ask today's government MSP (एमएसपी) and market rate for {_CROP_HI[crop]} in {_MANDI_HI[mandi]} mandi."
                return group, difficulty, call, hint

        crop, mandi = rng.choice(partitioner.mandi_pairs[split_name])
        group = f"mandi_pair_{crop}_{mandi}"
        if style == "last_week":
            call = {"intent": "mandi_price", "crop": crop, "mandi": mandi, "period": "last_week"}
            hint = f"Ask how {_CROP_HI[crop]} prices in {_MANDI_HI[mandi]} mandi moved over the last week (पिछले हफ्ते / सप्ताह, trend vs current rate)."
            return group, difficulty, call, hint
        if style == "min_max":
            pt = rng.choice(["max", "min"])
            pt_hi = "ऊपर / अधिकतम (max)" if pt == "max" else "कम सूं कम / न्यूनतम (min)"
            call = {"intent": "mandi_price", "crop": crop, "mandi": mandi, "day": "today", "price_type": pt}
            hint = f"Ask specifically for today's {pt_hi} auction rate of {_CROP_HI[crop]} in {_MANDI_HI[mandi]} mandi."
            return group, difficulty, call, hint
        if style == "quantity":
            qty = rng.choice([4, 6, 8, 10, 12, 18, 25, 30])
            call = {"intent": "mandi_price", "crop": crop, "mandi": mandi, "day": "today", "quantity_qtl": qty}
            hint = f"Farmer has {qty} quintals of {_CROP_HI[crop]} to sell in {_MANDI_HI[mandi]} mandi; ask today's rate and approximate total value."
            return group, "numeral_heavy", call, hint

        call = {"intent": "mandi_price", "crop": crop, "mandi": mandi, "day": day}
        hint = f"Ask {day}'s standard/modal mandi price for {_CROP_HI[crop]} in {_MANDI_HI[mandi]} mandi (do NOT ask for min/max/MSP or last week)."
        return group, difficulty, call, hint

    if intent == "weather_forecast":
        difficulty = rng.choices(
            ["clean_core", "dialect_heavy", "numeral_heavy", "code_mixed"],
            weights=[0.35, 0.35, 0.15, 0.15],
            k=1,
        )[0]
        if allow_not_found and rng.random() < 0.05:
            for _ in range(30):
                bad_dist_id = rng.choice(sorted(_UNKNOWN_MANDIS.keys()))
                bad_dist_hi = _UNKNOWN_MANDIS[bad_dist_id]
                ev = rng.choice(_WEATHER_EVENTS)
                group = f"weather_notfound_{bad_dist_id}_{ev}"
                if partitioner.claim_group(split_name, intent, group):
                    call = {"intent": "weather_forecast", "district": bad_dist_id, "day": "today", "event": ev}
                    return (
                        group,
                        difficulty,
                        call,
                        f"Ask weather in {bad_dist_hi} (tool_result is not_found -> reply honestly that forecast is unavailable; do NOT include any digits).",
                    )

        day_choice = rng.choice(["today", "tomorrow", "tonight", "next_3_days", "next_5_days"])
        omit_event = is_v2 and (rng.random() < 0.35) and bool(partitioner.weather_general_districts[split_name])
        if omit_event:
            dist = rng.choice(partitioner.weather_general_districts[split_name])
            group = f"weather_{dist}_general"
            if day_choice.startswith("next_"):
                days_n = int(day_choice.split("_")[1])
                call = {"intent": "weather_forecast", "district": dist, "days": days_n}
                hint = f"Ask general weather/temperature condition (do NOT mention rain/frost/fog/wind/hail/alert) in {_MANDI_HI[dist]} district for the next {days_n} days."
            else:
                call = {"intent": "weather_forecast", "district": dist, "day": day_choice}
                hint = f"Ask general weather/temperature condition (do NOT mention rain/frost/fog/wind/hail/alert) in {_MANDI_HI[dist]} district for {day_choice}."
        else:
            dist, event = rng.choice(partitioner.weather_pairs[split_name])
            group = f"weather_{dist}_{event}"
            if day_choice.startswith("next_"):
                days_n = int(day_choice.split("_")[1])
                call = {"intent": "weather_forecast", "district": dist, "days": days_n, "event": event}
                hint = f"Ask about {event} forecast in {_MANDI_HI[dist]} district over the next {days_n} days."
            else:
                call = {"intent": "weather_forecast", "district": dist, "day": day_choice, "event": event}
                hint = f"Ask about {event} / temperature forecast in {_MANDI_HI[dist]} district for {day_choice}."
        return group, difficulty, call, hint

    if intent == "govt_scheme":
        difficulty = rng.choices(
            ["clean_core", "dialect_heavy", "numeral_heavy", "code_mixed"],
            weights=[0.35, 0.25, 0.20, 0.20],
            k=1,
        )[0]
        if allow_not_found and rng.random() < 0.04:
            bad_s_id = rng.choice(sorted(_UNKNOWN_SCHEMES.keys()))
            bad_s_hi = _UNKNOWN_SCHEMES[bad_s_id]
            call = {"intent": "govt_scheme", "scheme": bad_s_id, "query": "subsidy"}
            return (
                f"scheme_notfound_{bad_s_id}",
                difficulty,
                call,
                f"Ask about {bad_s_hi} (tool_result is not_found -> reply honestly that details are unavailable; no digits).",
            )
        scheme = rng.choice(all_schemes)
        query_types = {
            "pm_kisan": ["status_check", "installment_amount", "ekyc", "aadhaar_seeding", "land_verification"],
            "pmfby": (
                ["claim_process", "deadline_hours", "premium_rabi", "premium_kharif", "premium_commercial", "helpline"]
                if is_v2
                else ["claim_process", "deadline_hours", "premium_rabi", "premium_kharif", "helpline"]
            ),
            "tarbandi": ["subsidy", "eligibility", "apply"],
            "pm_kusum": ["subsidy", "farmer_share", "documents", "apply"],
            "kcc": ["interest_rate", "subvention", "apply"],
            "diggi_subsidy": ["subsidy", "eligibility", "apply"],
            "micro_irrigation": ["subsidy", "apply"],
            "cm_kisan_raj": ["amount", "eligibility"],
            "soil_health_card": ["where", "fee"],
            "raj_kisan_sathi": ["machinery_subsidy", "apply"],
            "pashudhan_bima": ["subsidy", "apply"],
            "farm_pond": ["subsidy", "eligibility", "apply"],
            "gopal_credit_card": ["eligibility", "loan_limit"],
            "pkvy": ["assistance", "apply"],
            "kisan_kalyan_kosh": ["support"],
            "polyhouse_subsidy": ["subsidy", "apply"],
        }
        q_type = rng.choice(query_types.get(scheme, ["general"]))
        call = {"intent": "govt_scheme", "scheme": scheme, "query": q_type}
        hint = f"Farmer asks about '{q_type}' under {_SCHEME_HI[scheme]}."
        if is_v2 and rng.random() < 0.25:
            if scheme in ("tarbandi", "diggi_subsidy", "farm_pond") and q_type == "eligibility":
                land_v = rng.choice([1, 2, 3])
                call["land_ha"] = land_v
                hint = f"Farmer owns {land_v} hectares of land and asks if they qualify for '{q_type}' under {_SCHEME_HI[scheme]}."
            elif scheme == "pm_kusum" and q_type in ("subsidy", "farmer_share"):
                hp_v = rng.choice([3, 5])
                call["hp"] = hp_v
                hint = f"Farmer wants a {hp_v} HP solar pump and asks about '{q_type}' under {_SCHEME_HI[scheme]}."
            elif scheme == "kcc" and q_type in ("interest_rate", "subvention"):
                lakh_v = rng.choice([2, 3])
                call["amount_lakh"] = lakh_v
                hint = f"Farmer plans a {lakh_v} lakh rupee loan and asks about '{q_type}' under {_SCHEME_HI[scheme]}."
        return f"scheme_{scheme}_{q_type}", difficulty, call, hint

    if intent == "crop_advisory":
        difficulty = rng.choices(
            ["clean_core", "dialect_heavy", "numeral_heavy", "code_mixed"],
            weights=[0.35, 0.35, 0.15, 0.15],
            k=1,
        )[0]
        if allow_not_found and rng.random() < 0.04:
            crop = rng.choice(all_crops)
            bad_iss_id = rng.choice(sorted(_UNKNOWN_ADVISORY_ISSUES.keys()))
            bad_iss_hi = _UNKNOWN_ADVISORY_ISSUES[bad_iss_id]
            call = {"intent": "crop_advisory", "crop": crop, "issue": bad_iss_id}
            return (
                f"advisory_notfound_{crop}_{bad_iss_id}",
                difficulty,
                call,
                f"Farmer asks about '{bad_iss_hi}' in {_CROP_HI[crop]} (tool_result is not_found -> advise consulting local Krishi Vigyan Kendra, no digits).",
            )
        crop, issue = rng.choice(all_advisories)
        call = {"intent": "crop_advisory", "crop": crop, "issue": issue}
        hint = f"Farmer asks practical agronomy advice for '{issue}' in {_CROP_HI.get(crop, crop)} crop."
        if is_v2 and issue in ("first_irrigation", "weeds", "downy_mildew", "fertilizer") and rng.random() < 0.30:
            age_d = rng.choice([18, 20, 22, 25, 30])
            call["crop_age_days"] = age_d
            hint = f"Farmer's {_CROP_HI.get(crop, crop)} crop is {age_d} days old; asks practical advice for '{issue}'."
        return f"advisory_{crop}_{issue}", difficulty, call, hint

    if intent == "clarify":
        m_pick = rng.choice(all_mandis)
        c_pick = rng.choice(all_crops)
        clarify_cases: List[Tuple[Dict[str, Any], str, str]] = [
            (
                {"intent": "clarify", "missing": ["crop", "mandi"]},
                "clarify_crop_mandi",
                "Farmer asks for today's mandi rate without naming ANY crop or ANY mandi.",
            ),
            (
                {"intent": "clarify", "mandi": m_pick, "missing": ["crop"]},
                f"clarify_crop_{m_pick}",
                f"Farmer asks for {_MANDI_HI[m_pick]} mandi rate without naming ANY crop.",
            ),
            (
                {"intent": "clarify", "crop": c_pick, "missing": ["mandi"]},
                f"clarify_mandi_{c_pick}",
                f"Farmer asks for {_CROP_HI[c_pick]} rate without naming ANY mandi or city.",
            ),
            (
                {"intent": "clarify", "missing": ["district"]},
                "clarify_district",
                "Farmer asks whether it will rain or be cold tomorrow without naming ANY district or city.",
            ),
            (
                {"intent": "clarify", "missing": ["scheme"]},
                "clarify_scheme",
                "Farmer asks about subsidy/installment status without naming ANY specific government scheme.",
            ),
            (
                {"intent": "clarify", "missing": ["crop", "issue"]},
                "clarify_crop_issue",
                "Farmer asks which medicine to spray in their field without naming ANY crop or disease.",
            ),
        ]
        call, group, hint = rng.choice(clarify_cases)
        return group, "ambiguous", call, hint

    # out_of_scope (20 diverse everyday rural non-agriculture topics; v2 adds natural Marwari greetings!)
    refusal_cases = [
        ("non_agriculture", "Farmer asks for today's India cricket match score or IPL result."),
        ("non_agriculture", "Farmer asks about upcoming Rajasthan election dates or political news."),
        ("non_agriculture", "Farmer asks for today's gold and silver rate in Jaipur jewellers market."),
        ("non_agriculture", "Farmer asks about 10th/12th RBSE board exam result dates."),
        ("non_agriculture", "Farmer asks for the price of a new motorcycle or tractor showroom EMI."),
        ("non_agriculture", "Farmer asks about kabaddi match timing or Olympic medal count."),
        ("non_agriculture", "Farmer asks how to recharge a mobile SIM data pack."),
        ("non_agriculture", "Farmer asks for a recipe to cook dal baati churma at home."),
        ("travel_not_supported", "Farmer asks for train timing from Jodhpur to Jaipur tonight."),
        ("travel_not_supported", "Farmer asks for roadways bus fare from Bikaner to Nagaur."),
        ("travel_not_supported", "Farmer asks to book a sleeper train ticket to Ahmedabad."),
        ("travel_not_supported", "Farmer asks for road distance and highway toll charges to Delhi."),
        ("medical_advice", "Farmer asks which fever tablet to take for body ache and chills."),
        ("medical_advice", "Farmer asks for cough syrup or home medicine for a child's cold."),
        ("medical_advice", "Farmer asks which blood pressure or sugar pill to take daily."),
        ("medical_advice", "Farmer asks for painkiller medicine for knee or back pain."),
        ("entertainment", "Farmer asks the assistant to sing a Rajasthani folk song (Kesariya Balam)."),
        ("entertainment", "Farmer asks for a funny Marwari joke or story for children."),
        ("entertainment", "Farmer asks which new Hindi movie is playing in the cinema hall."),
        ("banking_safety", "Farmer asks for help resetting an ATM PIN, UPI PIN, or sharing bank OTP."),
    ]
    if is_v2:
        refusal_cases.extend(
            [
                ("casual_greeting", "Farmer simply greets the assistant warmly in Marwari ('Ram Ram sa / Khamma Ghani, how are you?') with no farm query."),
                ("casual_greeting", "Farmer asks who is speaking on the other end and makes brief friendly chitchat without any crop/mandi/weather/scheme question."),
                ("casual_greeting", "Farmer says thank you and goodbye politely in Marwari after chatting, with no agriculture request."),
                ("casual_greeting", "Farmer asks casual small talk about tea/family/how the day is going in rural Marwari."),
            ]
        )
    reason, hint = rng.choice(refusal_cases)
    call = {"intent": "out_of_scope", "reason": reason}
    return f"refusal_{reason}", "refusal", call, hint


def generate_scenario_blueprints_for_deficits(
    deficits: Dict[str, Dict[str, int]],
    partitioner: DisjointSplitPartitioner,
    seed: int = 42,
    oversample_factor: float = 1.25,
    round_idx: int = 1,
    seq_start: int = 1,
    min_open_bucket: int = 16,
    phrasing_profile: str = "v1",
) -> Tuple[List[ScenarioBlueprint], int]:
    """
    Generate scenario blueprints ONLY for `(split, intent)` pairs with positive deficit,
    using globally unique monotonic IDs (`p2_{split}_{seq:06d}`) and a minimum candidate floor
    so small refill deficits do not starve prematurely.
    """
    rng = random.Random(seed)
    all_bps: List[ScenarioBlueprint] = []
    next_seq = seq_start
    for split_name in ("val", "synth_test", "train"):
        split_def = deficits.get(split_name, {})
        split_bps: List[ScenarioBlueprint] = []
        for intent in INTENT_WEIGHTS.keys():
            need_n = int(split_def.get(intent, 0))
            if need_n <= 0:
                continue
            gen_n = max(min_open_bucket, need_n, int(math.ceil(need_n * oversample_factor)))
            for _ in range(gen_n):
                seq_id = next_seq
                next_seq += 1
                group, diff, call, hint = _build_scenario_for_intent(
                    intent=intent,
                    split_name=split_name,
                    partitioner=partitioner,
                    rng=rng,
                    phrasing_profile=phrasing_profile,
                )
                tool_res = execute_tool_call(call) if intent in ACTION_INTENTS else None
                split_bps.append(
                    ScenarioBlueprint(
                        scenario_id=f"p2_{split_name}_{seq_id:06d}",
                        split=split_name,
                        scenario_group=group,
                        intent=intent,
                        difficulty=diff,
                        tool_call=call,
                        tool_result=tool_res,
                        prompt_hint=hint,
                    )
                )
        rng.shuffle(split_bps)
        all_bps.extend(split_bps)
    return all_bps, next_seq


def generate_scenario_blueprints(
    n_train: int = 4500,
    n_val: int = 500,
    n_synth_test: int = 500,
    seed: int = 42,
    oversample_factor: float = 1.25,
    partitioner: Optional[DisjointSplitPartitioner] = None,
) -> Dict[str, List[ScenarioBlueprint]]:
    """Backward-compatible wrapper returning split-keyed blueprints with guaranteed split isolation."""
    part = partitioner or DisjointSplitPartitioner(seed=seed)
    deficits = {
        "train": _allocate_counts(n_train),
        "val": _allocate_counts(n_val),
        "synth_test": _allocate_counts(n_synth_test),
    }
    flat, _ = generate_scenario_blueprints_for_deficits(
        deficits=deficits,
        partitioner=part,
        seed=seed,
        oversample_factor=oversample_factor,
        round_idx=1,
        min_open_bucket=1,
    )
    out: Dict[str, List[ScenarioBlueprint]] = {"train": [], "val": [], "synth_test": []}
    for bp in flat:
        out[bp.split].append(bp)
    return out


# ---- Gate 8: Query-to-Slot Alignment & Noisy Entity Recoverability ----

def _has_bound_num_unit(clean_text: str, num_str: str, unit_words: Sequence[str], max_gap_chars: int = 8) -> bool:
    """
    Require `num_str` to be locally bound to one of `unit_words` without intervening digits or clause breaks
    while preserving decimal points inside floats like `1.5` (fixes Codex M10: rejects `2 बीघा जमीन` for land_ha,
    `5 सोलर पंप` for hp, `3 साल के 2 लाख` for amount_lakh=3, and `20 किलो खाद किस दिन` for crop_age_days=20!).
    """
    if num_str not in extract_numbers(clean_text):
        return False
    # Preserve decimal points between digits (normalize_devanagari strips '.' turning '1.5' into '1 5')!
    txt_n = unicodedata.normalize("NFC", clean_text).translate(_DEVANAGARI_DIGITS).lower()
    txt_n = re.sub(r"\s+", " ", txt_n).strip()
    unit_alt = "|".join(re.escape(unicodedata.normalize("NFC", u).lower()) for u in unit_words)
    n_esc = re.escape(num_str)
    pat_after = rf"(?<!\d){n_esc}(?!\d)[^\d,?!।]{{0,{max_gap_chars}}}(?:{unit_alt})"
    pat_before = rf"(?:{unit_alt})[^\d,?!।]{{0,{max_gap_chars}}}(?<!\d){n_esc}(?!\d)"
    return bool(re.search(pat_after, txt_n) or re.search(pat_before, txt_n))


def verify_query_matches_tool_call(
    clean_text: str,
    noisy_asr: str,
    tool_call: Dict[str, Any],
    strict_unlabelled_cues: bool = True,
) -> Tuple[bool, Optional[str]]:
    """
    Verify that:
      1. `clean_text` aligns with every entity, quantity, temporal horizon, weather event,
         and scheme query in `tool_call` (and strictly omits `clarify.missing` slots).
      2. `noisy_asr` preserves exact numeric quantities/days, keeps every target entity
         recoverable (not deleted), and does not mutate one known crop/mandi into another.
    """
    c_norm = normalize_devanagari(clean_text).translate(_DEVANAGARI_DIGITS)
    n_norm = normalize_devanagari(noisy_asr).translate(_DEVANAGARI_DIGITS)
    intent = str(tool_call.get("intent", ""))

    required_entity_surfaces: List[Tuple[str, Sequence[str]]] = []

    if intent == "mandi_price":
        crops = [c.strip() for c in str(tool_call.get("crop", "")).split(",") if c.strip()]
        for crop in crops:
            surfaces = _CROP_SURFACES.get(crop, (normalize_devanagari(crop),))
            if not _surface_in_text(c_norm, surfaces):
                return False, f"clean_missing_crop:{crop}"
            required_entity_surfaces.append((f"crop:{crop}", surfaces))
        mandis = [m.strip() for m in str(tool_call.get("mandi", "")).split(",") if m.strip()]
        for mandi in mandis:
            surfaces = _MANDI_SURFACES.get(mandi, (normalize_devanagari(mandi),))
            if not _surface_in_text(c_norm, surfaces):
                return False, f"clean_missing_mandi:{mandi}"
            required_entity_surfaces.append((f"mandi:{mandi}", surfaces))
        if tool_call.get("quantity_qtl") is not None:
            q_int = int(tool_call["quantity_qtl"])
            q_cues = _SPOKEN_QTY_WORDS.get(q_int, (str(q_int),))
            has_q = any(
                re.search(rf"(?<!\d){re.escape(c)}(?!\d)", c_norm) if c.isdigit() else (f" {c} " in f" {c_norm} ")
                for c in q_cues
            )
            if not has_q:
                return False, f"clean_missing_qty:{q_int}"
            if any(u in c_norm for u in ("किलो", "ग्राम", "kg")) and not any(
                u in c_norm for u in ("क्विंटल", "बोरी", "quintal")
            ):
                return False, "clean_qty_wrong_unit"
        day_val = str(tool_call.get("day", "")).lower()
        period_val = str(tool_call.get("period", "")).lower()
        if period_val == "last_week":
            if any(m in c_norm for m in _FUTURE_WEEK_CONTRADICTIONS):
                return False, "clean_last_week_has_future_cue"
            if not any(m in c_norm for m in _LAST_WEEK_MARKERS):
                return False, "clean_missing_last_week_cue"
        elif day_val == "yesterday":
            if any(m in c_norm for m in _LAST_WEEK_MARKERS):
                return False, "clean_yesterday_has_last_week_cue"
            if not any(m in c_norm for m in _YESTERDAY_MARKERS):
                return False, "clean_missing_yesterday_cue"
        elif day_val == "today":
            if any(m in c_norm for m in _TODAY_CONTRADICTION_MARKERS):
                return False, "clean_today_has_yesterday_cue"
            if strict_unlabelled_cues and any(m in c_norm for m in _LAST_WEEK_MARKERS):
                return False, "clean_unlabelled_last_week_cue"
        pt_val = str(tool_call.get("price_type", "")).lower()
        if pt_val == "msp":
            if not any(m in c_norm for m in _MSP_MARKERS):
                return False, "clean_missing_msp_cue"
        elif pt_val == "max":
            if any(m in c_norm for m in _PRICE_MIN_MARKERS):
                return False, "clean_price_max_contradiction_min"
            if not any(m in c_norm for m in _PRICE_MAX_MARKERS):
                return False, "clean_missing_price_max_cue"
        elif pt_val == "min":
            if any(m in c_norm for m in _PRICE_MAX_MARKERS):
                return False, "clean_price_min_contradiction_max"
            if not any(m in c_norm for m in _PRICE_MIN_MARKERS):
                return False, "clean_missing_price_min_cue"
        elif strict_unlabelled_cues:
            if any(m in c_norm for m in _UNLABELLED_MINMAX_CUES):
                return False, "clean_unlabelled_price_type_minmax"
            if any(m in c_norm for m in _MSP_MARKERS):
                return False, "clean_unlabelled_price_type_msp"

    elif intent == "weather_forecast":
        dists = [d.strip() for d in str(tool_call.get("district", "")).split(",") if d.strip()]
        for dist in dists:
            surfaces = _MANDI_SURFACES.get(dist, (normalize_devanagari(dist),))
            if not _surface_in_text(c_norm, surfaces):
                return False, f"clean_missing_district:{dist}"
            required_entity_surfaces.append((f"district:{dist}", surfaces))
        if tool_call.get("days") is not None:
            d_int = int(float(tool_call["days"]))
            cues = _DAY_NUM_WORDS.get(d_int, (str(d_int),))
            has_days = any(
                re.search(rf"(?<!\d){re.escape(cue)}(?!\d)", c_norm) if cue.isdigit() else (f" {cue} " in f" {c_norm} ")
                for cue in cues
            )
            if not has_days:
                return False, f"clean_missing_days:{d_int}"
        elif tool_call.get("day"):
            w_day = str(tool_call["day"]).lower()
            d_kws = _WEATHER_DAY_KEYWORDS.get(w_day)
            if d_kws and not any(kw in c_norm for kw in d_kws):
                return False, f"clean_missing_weather_day:{w_day}"
        if tool_call.get("event"):
            ev = str(tool_call["event"]).lower()
            ev_kws = _WEATHER_EVENT_KEYWORDS.get(ev)
            if ev_kws and not any(kw in c_norm for kw in ev_kws):
                return False, f"clean_missing_weather_event:{ev}"
        else:
            # Event intentionally omitted -> reject utterances mentioning specific or inflected hazards (Claude B2, Minor 1 / Codex M11)
            has_exact_hz = any(
                (hw in c_norm if " " in hw else f" {hw} " in f" {c_norm} ")
                for hw in _EXPLICIT_WEATHER_HAZARD_WORDS
            )
            has_inflected_hz = any(
                tok.startswith(pref) for tok in c_norm.split() for pref in _WEATHER_HAZARD_PREFIXES
            )
            if has_exact_hz or has_inflected_hz:
                return False, "clean_unlabelled_weather_event"

    elif intent == "govt_scheme":
        schemes = [s.strip() for s in str(tool_call.get("scheme", "")).split(",") if s.strip()]
        for scheme in schemes:
            surfaces = _SCHEME_SURFACES.get(scheme, (normalize_devanagari(scheme),))
            if not _surface_in_text(c_norm, surfaces):
                return False, f"clean_missing_scheme:{scheme}"
            required_entity_surfaces.append((f"scheme:{scheme}", surfaces))
        q_val = str(tool_call.get("query", "")).lower().strip()
        q_kws = _SCHEME_QUERY_KEYWORDS.get(q_val)
        if q_kws and not any(normalize_devanagari(kw) in c_norm for kw in q_kws):
            return False, f"clean_missing_scheme_query:{q_val}"
        if tool_call.get("land_ha") is not None:
            lv = str(int(tool_call["land_ha"])) if float(tool_call["land_ha"]).is_integer() else str(tool_call["land_ha"])
            if not _has_bound_num_unit(clean_text, lv, ("हेक्टेयर", "हैक्टेयर", "हेक्टर", "hectare", "ha")):
                return False, f"clean_missing_land_ha:{lv}"
        if tool_call.get("hp") is not None:
            hv = str(int(tool_call["hp"])) if float(tool_call["hp"]).is_integer() else str(tool_call["hp"])
            if not _has_bound_num_unit(clean_text, hv, ("एचपी", "हॉर्स", "हार्स", "hp")):
                return False, f"clean_missing_hp:{hv}"
        if tool_call.get("amount_lakh") is not None:
            av = str(int(tool_call["amount_lakh"])) if float(tool_call["amount_lakh"]).is_integer() else str(tool_call["amount_lakh"])
            if not _has_bound_num_unit(clean_text, av, ("लाख", "lakh")):
                return False, f"clean_missing_amount_lakh:{av}"

    elif intent == "crop_advisory":
        crops = [c.strip() for c in str(tool_call.get("crop", "")).split(",") if c.strip()]
        for crop in crops:
            surfaces = _CROP_SURFACES.get(crop, (normalize_devanagari(crop),))
            if not _surface_in_text(c_norm, surfaces):
                return False, f"clean_missing_crop:{crop}"
            required_entity_surfaces.append((f"crop:{crop}", surfaces))
        issue = str(tool_call.get("issue", "")).strip()
        kws = tuple(normalize_devanagari(kw) for kw in _ISSUE_KEYWORDS.get(issue, (issue,)) if normalize_devanagari(kw))
        specific_kws = tuple(k for k in kws if k not in ("रोग", "बीमारी", "समस्या", "दवाई")) or kws
        if strict_unlabelled_cues:
            # Token-boundary match required on P2-v2 so inflected substrings like पकण/सूखती/मुरझावण cannot crash Arm F (Claude R1)!
            if not _surface_in_text(c_norm, specific_kws):
                return False, f"clean_missing_issue:{issue}"
            eff_issue_kws = specific_kws
        else:
            eff_issue_kws = specific_kws if any(kw in c_norm for kw in specific_kws) else kws
            if not any(kw in c_norm for kw in eff_issue_kws):
                return False, f"clean_missing_issue:{issue}"
        required_entity_surfaces.append((f"issue:{issue}", eff_issue_kws))
        if tool_call.get("crop_age_days") is not None:
            cd = str(int(tool_call["crop_age_days"]))
            if not _has_bound_num_unit(clean_text, cd, ("दिन", "दिनों", "रोज", "days"), max_gap_chars=6):
                return False, f"clean_missing_crop_age_days:{cd}"

    elif intent == "clarify":
        missing = set(tool_call.get("missing") or [])
        if "crop" in missing and _detect_known_entities(c_norm, _CROP_SURFACES):
            return False, "clarify_clean_contains_missing_crop"
        if ("mandi" in missing or "district" in missing) and _detect_known_entities(c_norm, _MANDI_SURFACES):
            return False, "clarify_clean_contains_missing_location"
        if "scheme" in missing and _detect_known_entities(c_norm, _SCHEME_SURFACES):
            return False, "clarify_clean_contains_missing_scheme"
        if "issue" in missing:
            for iss_kws in _ISSUE_KEYWORDS.values():
                if any(f" {normalize_devanagari(kw)} " in f" {c_norm} " for kw in iss_kws if kw not in ("रोग", "कीड़ा", "पत्ता", "बीज")):
                    return False, "clarify_clean_contains_missing_issue"
        if tool_call.get("mandi"):
            m_id = str(tool_call["mandi"])
            m_surfs = _MANDI_SURFACES.get(m_id, (m_id,))
            if not _surface_in_text(c_norm, m_surfs):
                return False, f"clarify_missing_given_mandi:{m_id}"
            required_entity_surfaces.append((f"mandi:{m_id}", m_surfs))
        if tool_call.get("crop"):
            c_id = str(tool_call["crop"])
            c_surfs = _CROP_SURFACES.get(c_id, (c_id,))
            if not _surface_in_text(c_norm, c_surfs):
                return False, f"clarify_missing_given_crop:{c_id}"
            required_entity_surfaces.append((f"crop:{c_id}", c_surfs))

    # Noisy-ASR recoverability checks (Codex B3 / Claude M2):
    # 1. Exact numeric token preservation across clean_text and noisy_asr
    clean_nums = extract_numbers(clean_text)
    noisy_nums = extract_numbers(noisy_asr)
    if clean_nums != noisy_nums:
        return False, f"noisy_number_mismatch:{sorted(clean_nums)}!={sorted(noisy_nums)}"

    # 2. Noisy corruption must not mutate into a DIFFERENT known crop or mandi
    clean_crops = _detect_known_entities(c_norm, _CROP_SURFACES)
    noisy_crops = _detect_known_entities(n_norm, _CROP_SURFACES)
    if noisy_crops - clean_crops:
        return False, f"noisy_mutated_to_wrong_crop:{sorted(noisy_crops - clean_crops)[0]}"

    clean_mandis = _detect_known_entities(c_norm, _MANDI_SURFACES)
    noisy_mandis = _detect_known_entities(n_norm, _MANDI_SURFACES)
    if noisy_mandis - clean_mandis:
        return False, f"noisy_mutated_to_wrong_mandi:{sorted(noisy_mandis - clean_mandis)[0]}"

    # 3. Target entities must remain recoverable (not deleted) in noisy_asr
    for ent_label, surfs in required_entity_surfaces:
        if not _surface_recoverable_in_noisy(n_norm, surfs):
            return False, f"noisy_missing_entity:{ent_label}"

    return True, None


# ---- Teacher Prompt Construction & Validation ----

_V2_PHRASING_REGISTERS: Tuple[Tuple[str, str], ...] = (
    ("short_elliptical", "Very brief, terse natural farmer voice query (4 to 9 words), omitting polite fillers while keeping every required entity and numeral intact."),
    ("colloquial_marwari", "Spoken western Rajasthan village Marwari with natural oral cadence, rhetorical particles, and authentic regional verbs."),
    ("situational_farmer", "Conversational farmer context mentioning field/sale situation briefly before the core request (10 to 22 words)."),
    ("paraphrase_natural", "Use natural rural farmer phrasing around the scheme/crop/weather topic (still naming the exact entity/scheme and numbers required by the tool call)."),
    ("code_mixed_rural", "Natural Marwari/Hindi speech mixed with 1 or 2 everyday English words (rate, weather, subsidy, loan, spray, portal)."),
)


def _select_v2_register(bp: ScenarioBlueprint, rng: Optional[random.Random]) -> Tuple[str, str]:
    """Avoid conflicting difficulty/register pairs (Codex m4: code_mixed_rural only for code_mixed difficulty!)."""
    if bp.difficulty == "code_mixed":
        pool = [r for r in _V2_PHRASING_REGISTERS if r[0] in ("code_mixed_rural", "colloquial_marwari")]
    elif bp.difficulty == "numeral_heavy":
        pool = [r for r in _V2_PHRASING_REGISTERS if r[0] not in ("short_elliptical", "code_mixed_rural")]
    else:
        pool = [r for r in _V2_PHRASING_REGISTERS if r[0] != "code_mixed_rural"]
    return rng.choice(pool) if rng is not None else pool[0]


def build_teacher_prompt(
    bp: ScenarioBlueprint,
    asr_exemplars: Sequence[Dict[str, str]],
    phrasing_profile: str = "v1",
    rng: Optional[random.Random] = None,
    register_override: Optional[Tuple[str, str]] = None,
) -> str:
    """Build a compact, strict JSON-only generation prompt grounded in real P1 Whisper errors."""
    ex_lines = "\n".join(
        f'- CLEAN: "{e["clean_ref"][:120]}" -> REAL_WHISPER_NOISY: "{e["whisper_hyp"][:120]}"'
        for e in asr_exemplars
    )
    tool_call_json = json.dumps(bp.tool_call, ensure_ascii=False, separators=(",", ":"))
    tool_result_json = (
        json.dumps(bp.tool_result, ensure_ascii=False, separators=(",", ":"))
        if bp.tool_result is not None
        else "null (no tool needed; ask clarifying question or politely refuse)"
    )

    style_note = {
        "clean_core": "Natural rural Marwari/Rajasthani spoken by a farmer (Devanagari script).",
        "dialect_heavy": "Authentic western Rajasthan Marwari phrasing (e.g., म्हारे, कतरो, कांई, आवसी, पाळो, चाल रह्यो है, सा).",
        "numeral_heavy": "Include natural spoken numbers/quantities in standard digits matching the slots.",
        "code_mixed": "Marwari/Hindi base with 1 or 2 common English agri/portal words (rate, MSP, e-KYC, portal, weather, drip, DAP).",
        "ambiguous": "Short ambiguous farmer question strictly omitting the slot(s) listed in `missing`.",
        "refusal": "Natural Marwari farmer question outside agriculture (matches `reason`).",
    }.get(bp.difficulty, "Natural rural Marwari farmer speech.")

    v2_register_line = ""
    word_range_rule = "8 to 24 words"
    if phrasing_profile == "v2":
        reg_name, reg_desc = register_override if register_override is not None else _select_v2_register(bp, rng)
        v2_register_line = f"Phrasing register (v2): {reg_name} ({reg_desc})\n"
        word_range_rule = "4 to 24 words matching the requested phrasing register"

    return (
        "You are generating 1 realistic training dialogue for a Marwari Farmer Voice Assistant.\n"
        f"Intent: {bp.intent}\n"
        f"Difficulty style: {bp.difficulty} ({style_note})\n"
        f"{v2_register_line}"
        f"Scenario: {bp.prompt_hint}\n"
        f"Fixed tool_call JSON: {tool_call_json}\n"
        f"Deterministic tool_result JSON: {tool_result_json}\n\n"
        "Real Whisper fine-tuned Marwari ASR errors from our validation set (mimic this error style in `noisy_asr`):\n"
        f"{ex_lines}\n\n"
        "Output ONLY one valid JSON object with exactly 3 string keys:\n"
        '{"clean_text": "...", "noisy_asr": "...", "reply_text": "..."}\n'
        "Strict rules:\n"
        f"1. `clean_text`: natural spoken Marwari farmer question matching EVERY entity/slot in Fixed tool_call ({word_range_rule}). For `clarify`, do NOT mention the missing slot(s).\n"
        "2. `noisy_asr`: realistic Whisper ASR Devanagari transcript of `clean_text` with 1 to 4 phonetic, vowel-matra, or word-split errors (must differ from `clean_text` yet keep entities recoverable).\n"
        "3. `reply_text`: concise spoken Marwari/Hindi reply (8 to 35 words, strictly <40 words, plain text, NO markdown bullets/asterisks/newlines/XML tags). "
        "CRITICAL: Use ONLY standard digits (like 24500, 72, 1.5, 60; NEVER spell out numbers in words like पचास हजार) and ONLY state numbers/facts present in `tool_result` with matching units (never cite arrival_qtl or dates as prices; if status is not_found, state politely that data is unavailable with ZERO numbers).\n"
        "Return ONLY the raw JSON object."
    )


def parse_teacher_json(raw_text: str) -> Optional[Dict[str, str]]:
    """Strictly extract `{"clean_text", "noisy_asr", "reply_text"}` with string type checks."""
    if not raw_text or not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    match = _JSON_OBJ_RE.search(text)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    raw_clean = obj.get("clean_text")
    raw_reply = obj.get("reply_text")
    raw_noisy = obj.get("noisy_asr", "")
    if not isinstance(raw_clean, str) or not isinstance(raw_reply, str):
        return None
    if raw_noisy is None:
        raw_noisy = ""
    elif not isinstance(raw_noisy, str):
        return None

    clean = raw_clean.strip()
    noisy = raw_noisy.strip()
    reply = raw_reply.strip()
    reply = re.sub(r"^<reply>\s*|\s*</reply>$", "", reply, flags=re.IGNORECASE).strip()
    if not clean or not reply:
        return None
    return {"clean_text": clean, "noisy_asr": noisy, "reply_text": reply}


def _has_foreign_script(text: str) -> bool:
    """Return True if text contains any non-Devanagari, non-ASCII letter or combining mark (e.g., Bengali/Gujarati/Urdu)."""
    for ch in unicodedata.normalize("NFC", text):
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M"):
            cp = ord(ch)
            is_deva = (0x0900 <= cp <= 0x097F) or (0xA8E0 <= cp <= 0xA8FF)
            is_ascii_latin = (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A)
            if not (is_deva or is_ascii_latin):
                return True
    return False


def _space_aware_cer(clean_norm: str, noisy_norm: str) -> float:
    """Compute character error rate including whitespace splits (so `नागौर -> ना गोर` > 0)."""
    rc = list(clean_norm)
    nc = list(noisy_norm)
    if not rc:
        return 0.0
    return levenshtein_ops(rc, nc)[0] / float(len(rc))


def validate_and_finalize_record(
    bp: ScenarioBlueprint,
    parsed: Optional[Dict[str, str]],
    gold_guard: GoldLeakageGuard,
    asr_model: RealASRErrorModel,
    rng: random.Random,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Apply all 8 deterministic verification gates.
    Returns `(final_record_or_None, status_reason)`.
    """
    if parsed is None:
        return None, "invalid_json"

    clean_text = re.sub(r"\s+", " ", parsed["clean_text"]).strip()
    noisy_asr = re.sub(r"\s+", " ", parsed.get("noisy_asr", "")).strip()
    reply_text = re.sub(r"\s+", " ", parsed["reply_text"]).strip()

    # Gate 1: Reasonable spoken lengths (<40 words strict), zero markdown, zero XML/control tags
    if not (3 <= len(clean_text.split()) <= 35):
        return None, "bad_clean_length"
    reply_words = reply_text.split()
    if not (4 <= len(reply_words) <= 39):
        return None, "bad_reply_length"
    if _MARKDOWN_RE.search(reply_text) or "\n" in parsed["reply_text"]:
        return None, "reply_has_markdown_or_newline"
    if _FORBIDDEN_TAG_RE.search(reply_text) or _FORBIDDEN_TAG_RE.search(clean_text) or _FORBIDDEN_TAG_RE.search(noisy_asr):
        return None, "contains_forbidden_xml_or_control_tags"

    # Gate 2: Shared strict flat 6-intent schema check
    schema_ok, schema_err = validate_tool_call_schema(bp.tool_call)
    if not schema_ok:
        return None, f"invalid_tool_call_schema:{schema_err}"

    # Gate 3: Devanagari script fidelity & zero foreign-script leakage (e.g., Bengali tokens from multilingual vocab)
    if _has_foreign_script(clean_text):
        return None, "foreign_script_in_clean"
    if _has_foreign_script(reply_text):
        return None, "foreign_script_in_reply"
    min_sfr = 0.65 if bp.difficulty == "code_mixed" else 0.85
    if script_fidelity_rate(clean_text) < min_sfr:
        return None, "low_clean_sfr"
    if script_fidelity_rate(reply_text) < 0.80:
        return None, "low_reply_sfr"

    # Gate 4: Realistic ASR noise separation (space-aware CER so compound splits count!)
    c_norm = normalize_devanagari(clean_text)
    n_norm = normalize_devanagari(noisy_asr) if noisy_asr else ""
    cer = _space_aware_cer(c_norm, n_norm) if n_norm else 0.0

    noise_source = "teacher_conditioned_p1_exemplars"
    need_fallback = (
        not noisy_asr
        or c_norm == n_norm
        or cer < 0.015
        or cer > 0.50
        or script_fidelity_rate(noisy_asr) < min_sfr
        or _has_foreign_script(noisy_asr)
    )
    if not need_fallback:
        # Also trigger fallback if teacher noise deleted/mutated an entity or number
        ok_align_pre, align_reason_pre = verify_query_matches_tool_call(clean_text, noisy_asr, bp.tool_call)
        if not ok_align_pre and align_reason_pre and align_reason_pre.startswith("noisy_"):
            need_fallback = True

    if need_fallback:
        noisy_asr = asr_model.corrupt_query(clean_text, rng=rng, target_char_rate=0.14)
        noise_source = "hybrid_p1_fallback"
        n_norm = normalize_devanagari(noisy_asr)
        cer = _space_aware_cer(c_norm, n_norm)
        if (
            c_norm == n_norm
            or cer < 0.01
            or cer > 0.55
            or script_fidelity_rate(noisy_asr) < min_sfr
            or _has_foreign_script(noisy_asr)
        ):
            return None, "bad_noise_cer"

    # Gate 5: Strict zero Gold-100 contamination on BOTH clean_text and noisy_asr
    bad_c, _ = gold_guard.check(clean_text)
    bad_n, _ = gold_guard.check(noisy_asr)
    if bad_c or bad_n:
        return None, "gold_leakage_rejected"

    # Gate 6: Adversarial numeric/unit/number-word/status grounding against deterministic tool_result
    grounded, ungrounded_reasons = verify_reply_grounded(
        reply_text,
        bp.tool_result,
        user_text=clean_text,
    )
    if not grounded:
        return None, f"ungrounded:{','.join(ungrounded_reasons[:3])}"

    # Gate 8: Query-to-slot alignment & noisy entity recoverability
    aligned, align_err = verify_query_matches_tool_call(clean_text, noisy_asr, bp.tool_call)
    if not aligned:
        return None, f"query_slot_mismatch:{align_err}"

    # Gate 8b (Claude R1): Ensure clean_text itself satisfies round2_noise token-level recoverability
    # so Arm F (`build_realistic_vaani_noise_dataset`) can never crash on an accepted P2-v2 row!
    from src.data.round2_noise import detect_destroyed_slots_all

    d_cln, _s_cln, u_cln = detect_destroyed_slots_all(clean_text, clean_text, bp.tool_call)
    if u_cln or d_cln:
        return None, f"clean_unrecoverable_for_realistic_noise:{','.join(d_cln) or 'unsafe'}"

    # Gate 7: Construct canonical two-step paired record matching `sft_gemma.py`
    tool_call_text = f"<tool_call>{json.dumps(bp.tool_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
    tool_result_text = (
        format_tool_result(bp.tool_result)
        if (bp.intent in ACTION_INTENTS and bp.tool_result is not None)
        else None
    )
    wrapped_reply = f"<reply>{reply_text}</reply>"

    record: Dict[str, Any] = {
        "id": bp.scenario_id,
        "split": bp.split,
        "scenario_group": bp.scenario_group,
        "intent": bp.intent,
        "difficulty": bp.difficulty,
        "clean_text": clean_text,
        "noisy_asr": noisy_asr,
        "tool_call": bp.tool_call,
        "tool_result": bp.tool_result,
        "tool_call_text": tool_call_text,
        "tool_result_text": tool_result_text,
        "reply_text": wrapped_reply,
        "system_prompt": TWO_STEP_SYSTEM_PROMPT,
        "noise_source": noise_source,
        "noisy_vs_clean_cer": round(cer, 4),
    }
    return record, "ok"


# ---- Generation Backends (Offline CPU Mock + MI300X Batched vLLM) ----

class MockTeacherBackend:
    """Deterministic offline teacher for fast CPU unit tests obeying all 8 gates."""

    _OPENERS = (
        "भाई जी", "सा", "बताओ", "कृपया बताओ", "जल्दी बताओ",
        "अरे सा", "म्हाने बताओ", "थोड़ा बताओ", "हुकम", "सही बताओ",
    )
    _TAILS = (
        "सही जानकारी देवो", "फटाफट बताओ", "विस्तार सूं बताओ", "साफ बताओ",
        "काम रो जवाब देवो", "ताजा अपडेट बताओ", "सीधो बताओ", "पक्की बात बताओ",
    )

    def __init__(self, asr_model: RealASRErrorModel, seed: int = 42) -> None:
        self.asr_model = asr_model
        self.rng = random.Random(seed)
        self._counter = 0

    def generate_batch(
        self, blueprints: Sequence[ScenarioBlueprint], prompts: Sequence[str]
    ) -> List[Tuple[str, str]]:
        outputs: List[Tuple[str, str]] = []
        for bp in blueprints:
            idx = self._counter
            self._counter += 1
            clean, reply = self._synthesize_pair(bp, idx)
            noisy = self.asr_model.corrupt_query(clean, rng=self.rng, target_char_rate=0.14)
            text = json.dumps(
                {"clean_text": clean, "noisy_asr": noisy, "reply_text": reply},
                ensure_ascii=False,
            )
            outputs.append((text, "stop"))
        return outputs

    def _synthesize_pair(self, bp: ScenarioBlueprint, idx: int) -> Tuple[str, str]:
        call = bp.tool_call
        res = bp.tool_result or {}
        opener = self._OPENERS[idx % len(self._OPENERS)]
        tail = self._TAILS[(idx // len(self._OPENERS)) % len(self._TAILS)]
        variant = (idx // (len(self._OPENERS) * len(self._TAILS))) % 5
        mid_word = ("आज", "अबे", "इण टेम", "खेत वास्ते", "किसान भाई खातिर")[variant]

        if bp.intent == "mandi_price":
            mandis = [m.strip() for m in str(call.get("mandi", "nagaur")).split(",") if m.strip()]
            crops = [c.strip() for c in str(call.get("crop", "jeera")).split(",") if c.strip()]
            m_his = [_MANDI_HI.get(m, _UNKNOWN_MANDIS.get(m, m)) for m in mandis]
            c_his = [_CROP_HI.get(c, _UNKNOWN_CROPS.get(c, c)) for c in crops]
            day = str(call.get("day", "today")).lower()
            day_phrase = "कल रो" if day == "yesterday" else "आज रो"

            if len(mandis) >= 2:
                clean = f"{opener} {m_his[0]} अर {m_his[1]} मंडी में {c_his[0]} रो {day_phrase} भाव {tail}?"
            elif len(crops) >= 2:
                clean = f"{opener} {m_his[0]} मंडी में {c_his[0]} अर {c_his[1]} रो {day_phrase} रेट {tail}?"
            elif call.get("quantity_qtl") is not None:
                qty = int(call["quantity_qtl"])
                clean = f"{opener} म्हारे कने {qty} क्विंटल {c_his[0]} है, {m_his[0]} मंडी में {day_phrase} भाव {tail}?"
            elif str(call.get("period", "")).lower() == "last_week":
                clean = f"{opener} {m_his[0]} मंडी में {c_his[0]} रो पिछले हफ्ते रो भाव {tail}?"
            elif str(call.get("price_type", "")).lower() == "msp":
                clean = f"{opener} {m_his[0]} मंडी में {c_his[0]} रो एमएसपी अर बाजार भाव {tail}?"
            elif str(call.get("price_type", "")).lower() in ("min", "max"):
                pt_w = "अधिकतम" if str(call.get("price_type", "")).lower() == "max" else "न्यूनतम"
                clean = f"{opener} {m_his[0]} मंडी में {c_his[0]} रो आज रो {pt_w} भाव {tail}?"
            else:
                clean = f"{opener} {m_his[0]} अनाज मंडी में {c_his[0]} रो {day_phrase} भाव कतरो है, {tail}?"

            if res.get("status") == "ok" and res.get("quotes"):
                q = res["quotes"][0]
                if "modal_price" in q:
                    reply = (
                        f"{m_his[0]} मंडी में {c_his[0]} रो औसत भाव {q['modal_price']} रुपया क्विंटल है, "
                        f"कम सूं कम {q['min_price']} अर ऊपर {q['max_price']} रुपया है।"
                    )
                else:
                    reply = f"{c_his[0]} रो सरकारी एमएसपी {q['msp_inr_per_qtl']} रुपया प्रति क्विंटल तय है।"
            else:
                reply = f"माफ करजो सा, {m_his[0]} मंडी में {c_his[0]} रो ताजा भाव अभी सूची में उपलब्ध कोनी है।"
            return clean, reply

        if bp.intent == "weather_forecast":
            d_raw = str(call.get("district", "jodhpur")).split(",")[0]
            d_hi = _MANDI_HI.get(d_raw, _UNKNOWN_MANDIS.get(d_raw, d_raw))
            ev_raw = str(call.get("event") or "").lower().strip()
            ev_hi = _WEATHER_EVENT_KEYWORDS.get(ev_raw, ("मौसम",))[0] if ev_raw else "मौसम"
            if call.get("days") is not None:
                dn = int(call["days"])
                clean = (
                    f"{opener} {d_hi} जिला में अगले {dn} दिन {ev_hi} अर मौसम रो हाल {tail}?"
                    if ev_raw
                    else f"{opener} {d_hi} जिला में अगले {dn} दिन रो तापमान अर मौसम {tail}?"
                )
            else:
                w_day = str(call.get("day", "today")).lower()
                day_hi = {"tomorrow": "कल", "tonight": "आज रात", "today": "आज"}.get(w_day, "आज")
                clean = (
                    f"{opener} {d_hi} इलाका में {day_hi} {ev_hi} अर तापमान रो अनुमान {tail}?"
                    if ev_raw
                    else f"{opener} {d_hi} इलाका में {day_hi} रो तापमान अर मौसम {tail}?"
                )
            if res.get("status") == "ok":
                reply = (
                    f"{d_hi} में न्यूनतम तापमान {res['min_temp_c']} डिग्री अर अधिकतम {res['max_temp_c']} डिग्री रहसी, "
                    f"बारिश री संभावना {res['rain_prob_pct']} परसेंट है।"
                )
            else:
                reply = f"माफ करजो सा, {d_hi} खातिर आज रो मौसम अनुमान अभी उपलब्ध कोनी है।"
            return clean, reply

        if bp.intent == "govt_scheme":
            s_raw = str(call.get("scheme", "pm_kisan"))
            s_hi = _SCHEME_HI.get(s_raw, _UNKNOWN_SCHEMES.get(s_raw, s_raw))
            q_label = str(call.get("query", "general")).replace("_", " ")
            q_hi_map = {
                "status check": "किस्त स्टेटस",
                "installment amount": "किस्त रकम",
                "ekyc": "ई-केवाईसी प्रक्रिया",
                "aadhaar seeding": "आधार लिंकिंग",
                "land verification": "जमाबंदी जांच",
                "claim process": "क्लेम तरीका",
                "deadline hours": "सूचना समय सीमा",
                "premium rabi": "रबी प्रीमियम",
                "premium kharif": "खरीफ प्रीमियम",
                "premium commercial": "व्यावसायिक फसल प्रीमियम",
                "helpline": "हेल्पलाइन नंबर",
                "subsidy": "अनुदान प्रतिशत",
                "eligibility": "पात्रता नियम",
                "apply": "ऑनलाइन आवेदन",
                "farmer share": "किसान हिस्सा",
                "documents": "जरूरी कागजात",
                "interest rate": "ब्याज दर",
                "subvention": "ब्याज छूट",
                "amount": "सालाना रकम",
                "where": "जांच केंद्र",
                "fee": "जांच शुल्क",
                "machinery subsidy": "कृषि यंत्र अनुदान",
                "loan limit": "कर्ज सीमा",
                "assistance": "आर्थिक सहायता",
                "support": "किसान मदद",
            }
            q_hi = q_hi_map.get(q_label, "पूरी जानकारी")
            sit_clause = ""
            if call.get("land_ha") is not None:
                sit_clause = f"म्हारे कने {call['land_ha']} हेक्टेयर जमीन है, "
            elif call.get("hp") is not None:
                sit_clause = f"म्हाने {call['hp']} एचपी सोलर पंप खातिर "
            elif call.get("amount_lakh") is not None:
                sit_clause = f"म्हाने {call['amount_lakh']} लाख लोन खातिर "
            clean = f"{opener} {mid_word} {sit_clause}{s_hi} में {q_hi} बाबत {tail}?"
            if res.get("status") != "ok":
                reply = f"माफ करजो सा, {s_hi} री जानकारी अभी राजस्थान योजना सूची में उपलब्ध कोनी है।"
            elif "installment_inr" in res:
                reply = f"{s_hi} में किसान ने हर साल {res['annual_benefit_inr']} रुपया अर हर किस्त में {res['installment_inr']} रुपया मिलै है।"
            elif "claim_deadline_hours" in res:
                reply = f"{s_hi} में फसल नुकसान री सूचना {res['claim_deadline_hours']} घंटा के अंदर हेल्पलाइन {res['helpline']} पे देणी पड़ै है।"
            elif "subsidy_pct" in res:
                reply = f"{s_hi} में सरकार {res['subsidy_pct']} परसेंट सब्सिडी देवै है अर राज किसान साथी पोर्टल सूं आवेदन करनो है।"
            else:
                reply = f"{s_hi} री जानकारी अर आवेदन खातिर नजदीकी ई-मित्र या कृषि विभाग सूं संपर्क कर सको हो।"
            return clean, reply

        if bp.intent == "crop_advisory":
            c_raw = str(call.get("crop", "jeera"))
            c_hi = _CROP_HI.get(c_raw, c_raw)
            issue = str(call.get("issue", "blight"))
            issue_hi = _ISSUE_KEYWORDS.get(issue, (issue,))[0]
            age_clause = f"{call['crop_age_days']} दिन री " if call.get("crop_age_days") is not None else ""
            clean = f"{opener} {mid_word} म्हारी {age_clause}{c_hi} री फसल में {issue_hi} समस्या खातिर {tail}?"
            if res.get("status") == "ok" and res.get("advisories"):
                adv = res["advisories"][0]
                if "days_after_sowing" in adv:
                    reply = f"{c_hi} में पहली सिंचाई बुवाई के {adv['days_after_sowing']} दिन बाद करणी सबसे बढ़िया रहै है।"
                elif "seed_rate_kg_per_ha" in adv:
                    reply = f"{c_hi} री बुवाई खातिर प्रति हेक्टेयर {adv['seed_rate_kg_per_ha']} किलो बीज दर उपयुक्त रहै है।"
                else:
                    reply = f"{c_hi} री सुरक्षा खातिर सही समय पे सिफारिश की गई दवाई रो शाम के समय छिड़काव करजो।"
            else:
                reply = f"माफ करजो सा, {c_hi} री इस समस्या खातिर नजदीकी कृषि विज्ञान केंद्र सूं सलाह लेवणो ठीक रहसी, जानकारी उपलब्ध कोनी है।"
            return clean, reply

        if bp.intent == "clarify":
            missing = set(call.get("missing") or ["crop"])
            if "mandi" in call:
                m_hi = _MANDI_HI.get(str(call["mandi"]), str(call["mandi"]))
                return (
                    f"{opener} {mid_word} {m_hi} अनाज मंडी रो भाव तेज है के मंदा, {tail}?",
                    f"{m_hi} मंडी रो सही भाव बतावण खातिर कृपया फसल रो नाम बताओ सा।",
                )
            if "crop" in call:
                c_hi = _CROP_HI.get(str(call["crop"]), str(call["crop"]))
                return (
                    f"{opener} {mid_word} {c_hi} रो भाव कतरो चाल रह्यो है, {tail}?",
                    f"{c_hi} रो सही भाव बतावण खातिर कृपया अपनी मंडी रो नाम बताओ सा।",
                )
            if "district" in missing:
                return (
                    f"{opener} {mid_word} खेत में काम करनो है, बारिश आवसी के नहीं, {tail}?",
                    "मौसम बतावण खातिर कृपया अपने जिला रो नाम बताओ सा।",
                )
            if "scheme" in missing:
                return (
                    f"{opener} {mid_word} म्हारे बैंक खातो में सरकारी सब्सिडी कद तक आवसी, {tail}?",
                    "कृपया बताओ सा कि आप किस सरकारी योजना री सब्सिडी पूछ रह्या हो?",
                )
            if "issue" in missing:
                return (
                    f"{opener} {mid_word} म्हारे खेत में कुणसी दवाई छिड़कनी चाहिजे, {tail}?",
                    "सही सलाह खातिर कृपया फसल अर रोग रो नाम बताओ सा।",
                )
            return (
                f"{opener} {mid_word} बाजार में ताजा भाव तेज चाल रह्यो है के मंदा, {tail}?",
                "कृपया फसल अर मंडी रो नाम बताओ ताकि सही भाव बता सकूं।",
            )

        # out_of_scope
        reason = str(call.get("reason", "non_agriculture"))
        if reason == "casual_greeting":
            clean = f"{opener} {mid_word} राम राम सा, घर परिवार में सब बढ़िया चाल रह्यो है के, {tail}?"
        elif reason == "medical_advice":
            clean = f"{opener} {mid_word} म्हारे बुखार अर कमजोरी लाग रही है, कुणसी गोली खाऊं, {tail}?"
        elif reason == "banking_safety":
            clean = f"{opener} {mid_word} मेरो यूपीआई पिन बदळणो है अर ओटीपी मदद चाहिजे, {tail}?"
        elif reason == "travel_not_supported":
            clean = f"{opener} {mid_word} शाम री रेलगाड़ी टिकट अर बस रो समय {tail}?"
        elif reason == "entertainment":
            clean = f"{opener} {mid_word} म्हाने एक बढ़िया राजस्थानी लोक गीत सुनाओ, {tail}?"
        else:
            clean = f"{opener} {mid_word} क्रिकेट मैच रो नतीजो अर फिल्म रो समय {tail}?"
        reply = "माफ करजो सा, मैं केवल मंडी भाव, मौसम, खेती सलाह अर सरकारी किसान योजनाओं में ही मदद कर सकूं हूं।"
        return clean, reply


class VLLMTeacherBackend:
    """
    High-throughput offline batched vLLM teacher (`Gemma-3-27B-IT` or `Qwen2.5-72B-Instruct`).

    Key runtime invariants:
      - Passes `limit_mm_per_prompt={"image": 0}` when supported so text-only Gemma-3 runs do
        not reserve multimodal image buffers.
      - Resolves chat template once up front (fail-closed; falls back to `AutoProcessor` if the
        tokenizer alone lacks a template; NEVER sends raw unformatted text).
      - Encodes prompt token IDs with `add_special_tokens=False`, asserts `<= 1` `<bos>` token,
        checks exact prompt+completion token budget against `max_model_len`, and sends
        `{"prompt_token_ids": ids}` to `llm.generate()` with per-request seeds.
      - Returns `(text, finish_reason)` tuples and enforces exact output cardinality.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_TEACHER_MODEL,
        model_revision: Optional[str] = None,
        tensor_parallel_size: int = 1,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.90,
        temperature: float = 0.75,
        top_p: float = 0.92,
        max_tokens: int = 512,
        seed: int = 42,
    ) -> None:
        from vllm import LLM, SamplingParams

        self.model_id = model_id
        self.model_revision = str(model_revision).strip() or None if model_revision else None
        self.max_model_len = max_model_len
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.base_seed = seed
        self._req_counter = 0
        self._sampling_params_cls = SamplingParams

        llm_kwargs: Dict[str, Any] = {
            "model": model_id,
            "dtype": "bfloat16",
            "tensor_parallel_size": tensor_parallel_size,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "trust_remote_code": False,
        }
        if self.model_revision and not Path(model_id).exists():
            llm_kwargs["revision"] = self.model_revision
            llm_kwargs["tokenizer_revision"] = self.model_revision
        try:
            sig = inspect.signature(LLM.__init__)
            if "limit_mm_per_prompt" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                llm_kwargs["limit_mm_per_prompt"] = {"image": 0}
        except (TypeError, ValueError):
            pass

        try:
            self.llm = LLM(**llm_kwargs)
        except (TypeError, ValueError) as exc:
            if "limit_mm_per_prompt" in llm_kwargs and (
                "limit_mm_per_prompt" in str(exc) or "multimodal" in str(exc).lower()
            ):
                llm_kwargs.pop("limit_mm_per_prompt", None)
                self.llm = LLM(**llm_kwargs)
            else:
                raise

        self.tokenizer = self.llm.get_tokenizer()
        self.template_renderer = self._resolve_template_renderer(model_id)

        # Preflight check on exact rendered prompt tokens (catches double-BOS & missing templates immediately)
        probe_ids = self._encode_prompt("probe")
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        if bos_id is not None and probe_ids.count(bos_id) > 1:
            raise RuntimeError(
                f"Double BOS detected in VLLMTeacherBackend prompt encoding for {model_id!r}: "
                f"bos_token_id={bos_id} appeared {probe_ids.count(bos_id)} times."
            )

    def _resolve_template_renderer(self, model_id: str) -> Tuple[Any, bool]:
        """Return `(renderer_with_apply_chat_template, supports_enable_thinking)` or raise."""
        candidates: List[Any] = [self.tokenizer]
        if not getattr(self.tokenizer, "chat_template", None):
            try:
                from transformers import AutoProcessor

                proc_kw: Dict[str, Any] = {}
                if self.model_revision and not Path(model_id).exists():
                    proc_kw["revision"] = self.model_revision
                candidates.append(AutoProcessor.from_pretrained(model_id, **proc_kw))
            except Exception:
                pass

        probe_msg = [{"role": "user", "content": "hello"}]
        for cand in candidates:
            if not hasattr(cand, "apply_chat_template"):
                continue
            for supports_thinking in (True, False):
                kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
                if supports_thinking:
                    kwargs["enable_thinking"] = False
                try:
                    rendered = cand.apply_chat_template(probe_msg, **kwargs)
                    if isinstance(rendered, str) and rendered.strip():
                        return cand, supports_thinking
                except TypeError:
                    continue
                except Exception:
                    break
        raise RuntimeError(
            f"Fail-closed: could not find a working chat_template on tokenizer or AutoProcessor for {model_id!r}."
        )

    def _encode_prompt(self, prompt: str) -> List[int]:
        renderer, supports_thinking = self.template_renderer
        msgs = [{"role": "user", "content": prompt}]
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if supports_thinking:
            kwargs["enable_thinking"] = False
        rendered = renderer.apply_chat_template(msgs, **kwargs)
        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        if bos_id is not None and ids.count(bos_id) > 1:
            raise RuntimeError(f"Double BOS detected during prompt encoding (count={ids.count(bos_id)}).")
        if len(ids) + self.max_tokens > self.max_model_len:
            raise ValueError(
                f"Prompt ({len(ids)} tokens) + max_tokens ({self.max_tokens}) exceeds "
                f"max_model_len ({self.max_model_len})."
            )
        return ids

    def generate_batch(
        self, blueprints: Sequence[ScenarioBlueprint], prompts: Sequence[str]
    ) -> List[Tuple[str, str]]:
        token_prompts = [{"prompt_token_ids": self._encode_prompt(p)} for p in prompts]
        params_list = []
        for _ in prompts:
            req_seed = self.base_seed + self._req_counter
            self._req_counter += 1
            params_list.append(
                self._sampling_params_cls(
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                    seed=req_seed,
                )
            )
        outputs = self.llm.generate(token_prompts, params_list)
        if len(outputs) != len(prompts):
            raise RuntimeError(
                f"vLLM output cardinality mismatch: sent {len(prompts)} prompts, received {len(outputs)} outputs."
            )
        results: List[Tuple[str, str]] = []
        for out in outputs:
            if out.outputs:
                first = out.outputs[0]
                results.append((first.text, str(getattr(first, "finish_reason", "stop"))))
            else:
                results.append(("", "empty"))
        return results


# ---- End-to-End Pipeline Orchestrator ----

def _atomic_write_jsonl(records: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp_{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _atomic_write_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp_{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dataset_hub_write_access(hub_repo: str, private: bool = True) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=hub_repo, repo_type="dataset", private=private, exist_ok=True)
    info = api.repo_info(repo_id=hub_repo, repo_type="dataset")
    if private and not getattr(info, "private", False):
        raise RuntimeError(f"Refusing upload: dataset repo {hub_repo!r} exists but is NOT private.")


def push_dataset_artifacts_to_hub(
    files: Sequence[Path],
    hub_repo: str,
    private: bool = True,
    commit_message: str = "Upload verified Phase P2 synthetic farmer dataset",
) -> str:
    """
    Upload all Phase P2 files in ONE atomic Hub commit (`create_commit`) and verify the
    resulting commit contains every expected file. Returns the immutable commit SHA.
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    verify_dataset_hub_write_access(hub_repo, private=private)
    api = HfApi()
    operations: List[Any] = []
    expected: List[str] = []
    for fpath in files:
        if not fpath.exists():
            raise FileNotFoundError(f"Missing expected dataset artifact: {fpath}")
        operations.append(CommitOperationAdd(path_in_repo=fpath.name, path_or_fileobj=str(fpath)))
        expected.append(fpath.name)

    commit_info = api.create_commit(
        repo_id=hub_repo,
        repo_type="dataset",
        operations=operations,
        commit_message=commit_message,
    )
    commit_oid = str(getattr(commit_info, "oid", "") or "")
    rev = commit_oid or None
    remote = set(api.list_repo_files(repo_id=hub_repo, repo_type="dataset", revision=rev))
    missing = [name for name in expected if name not in remote]
    if missing:
        raise RuntimeError(
            f"Remote HF dataset verification failed for {hub_repo}@{rev}: missing={missing}"
        )
    print(
        f"✓ Atomically pushed & verified {len(expected)} dataset files "
        f"-> https://huggingface.co/datasets/{hub_repo} (commit={commit_oid[:12] or 'head'})"
    )
    return commit_oid


def _load_existing_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def run_synth_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    if args.max_rounds < 1:
        raise ValueError(f"--max-rounds must be >= 1, got {args.max_rounds}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.n_train < 0 or args.n_val < 0 or args.n_synth_test < 0:
        raise ValueError("Split target counts must be non-negative.")
    if args.n_train + args.n_val + args.n_synth_test == 0:
        raise ValueError("At least one split target count must be positive.")

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.push_to_hub:
        verify_dataset_hub_write_access(args.hub_repo, private=not args.public_hub)

    # 1. Load held-out Gold-100 zero-leakage guard (+ optional extra exclusion JSONL such as frozen Dev-60!)
    gold_guard = GoldLeakageGuard.from_jsonl(args.gold_jsonl)
    extra_guard: Optional[GoldLeakageGuard] = None
    extra_excl_sha256: Optional[str] = None
    extra_excl_count = 0
    extra_excl_path = getattr(args, "extra_exclude_jsonl", None)
    if extra_excl_path:
        excl_p = Path(extra_excl_path)
        if not excl_p.exists():
            raise FileNotFoundError(f"--extra-exclude-jsonl not found: {excl_p}")
        extra_excl_sha256 = _file_sha256(excl_p)
        excl_rows = _load_existing_jsonl(excl_p)
        excl_prompts = [str(r.get("transcript_marwari") or r.get("clean_text") or "").strip() for r in excl_rows]
        excl_prompts = [p for p in excl_prompts if p]
        if not excl_prompts:
            raise ValueError(f"--extra-exclude-jsonl {extra_excl_path} contained zero prompts.")
        extra_excl_count = len(set(excl_prompts))
        extra_guard = GoldLeakageGuard(excl_prompts, min_distinct_prompts=extra_excl_count)

    # 2. Load Phase P1 validation ASR error model (pin exact HF revision when downloading)
    p1_source_rev: Optional[str] = None
    if args.asr_errors_jsonl:
        asr_path = Path(args.asr_errors_jsonl)
        asr_model = RealASRErrorModel.from_jsonl(asr_path)
    elif args.backend == "mock":
        asr_model = RealASRErrorModel.default_fallback()
    else:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        p1_info = api.repo_info(repo_id=args.asr_error_repo, repo_type="model")
        p1_source_rev = str(getattr(p1_info, "sha", "") or "") or None
        downloaded = hf_hub_download(
            repo_id=args.asr_error_repo,
            filename=args.asr_error_file,
            repo_type="model",
            revision=p1_source_rev,
        )
        asr_model = RealASRErrorModel.from_jsonl(downloaded, source_revision=p1_source_rev)

    print(f"[p2] Real ASR error profile: {json.dumps(asr_model.stats, ensure_ascii=False)}")

    # 3. Initialize teacher backend
    model_revision = getattr(args, "model_revision", None)
    model_revision = str(model_revision).strip() or None if model_revision else None
    if args.backend == "mock":
        backend: Any = MockTeacherBackend(asr_model=asr_model, seed=args.seed)
    elif args.backend == "vllm":
        backend = VLLMTeacherBackend(
            model_id=args.model_id,
            model_revision=model_revision,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
    else:
        raise ValueError(f"Unknown backend={args.backend!r}; expected 'mock' or 'vllm'")

    # 4. Pre-allocate exact per-(split, intent) quotas and persistent disjoint split partitioner
    targets = {"train": args.n_train, "val": args.n_val, "synth_test": args.n_synth_test}
    intent_targets: Dict[str, Dict[str, int]] = {
        sp: _allocate_counts(targets[sp]) for sp in ("train", "val", "synth_test")
    }
    partitioner = DisjointSplitPartitioner(seed=args.seed)

    phrasing_profile = str(getattr(args, "phrasing_profile", "v1"))
    config_sig_payload = {
        "backend": args.backend,
        "teacher_model": args.model_id if args.backend == "vllm" else "mock_offline",
        "teacher_model_revision": model_revision if args.backend == "vllm" else None,
        "phrasing_profile": phrasing_profile,
        "extra_exclude_sha256": extra_excl_sha256,
        "seed": args.seed,
        "targets": targets,
        "asr_source_sha256": asr_model.stats.get("source_sha256"),
    }
    config_fingerprint = hashlib.sha256(
        json.dumps(config_sig_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    meta_path = out_dir / "checkpoint_meta.json"

    accepted: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "synth_test": []}
    accepted_by_intent: Dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "synth_test": Counter(),
    }
    seen_all_texts: Set[str] = set()
    seen_ids: Set[str] = set()
    seen_cross_split_ngrams: Dict[str, List[Set[str]]] = {"train": [], "val": [], "synth_test": []}

    rejection_counts: Counter[str] = Counter()
    register_generated: Counter[str] = Counter()
    register_accepted: Counter[str] = Counter()
    total_generated = 0
    total_evaluated = 0
    next_seq = 1

    if getattr(args, "resume", False):
        if not meta_path.exists():
            raise RuntimeError(
                f"--resume requested for {out_dir}, but immutable checkpoint metadata {meta_path} is missing."
            )
        prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if prev_meta.get("config_fingerprint") != config_fingerprint:
            raise RuntimeError(
                f"Refusing incompatible --resume in {out_dir}: checkpoint config "
                f"{prev_meta.get('config')} != current {config_sig_payload}."
            )
        next_seq = max(1, int(prev_meta.get("next_seq", 1)))
        total_generated = int(prev_meta.get("total_generated", 0))
        total_evaluated = int(prev_meta.get("total_evaluated", 0))

        for sp, fname in (("train", "train.jsonl"), ("val", "val.jsonl"), ("synth_test", "synth_test.jsonl")):
            loaded = _load_existing_jsonl(out_dir / fname)
            for rec in loaded:
                intent = str(rec["intent"])
                if accepted_by_intent[sp][intent] >= intent_targets[sp][intent]:
                    continue
                rec_id = str(rec["id"])
                if rec_id in seen_ids:
                    raise RuntimeError(f"Corrupt checkpoint: duplicate id={rec_id!r} on resume.")
                if extra_guard is not None and (
                    extra_guard.check(rec["clean_text"])[0] or extra_guard.check(rec["noisy_asr"])[0]
                ):
                    raise RuntimeError(f"Corrupt checkpoint: resumed row {rec_id!r} violates --extra-exclude-jsonl guard!")
                # Advance monotonic next_seq past any numeric suffix in loaded IDs
                m_seq = re.search(r"(\d+)$", rec_id)
                if m_seq:
                    next_seq = max(next_seq, int(m_seq.group(1)) + 1)
                partitioner.register_existing(sp, intent, str(rec.get("scenario_group", "")))
                c_n = normalize_devanagari(rec["clean_text"])
                n_n = normalize_devanagari(rec["noisy_asr"])
                seen_ids.add(rec_id)
                seen_all_texts.add(c_n)
                seen_all_texts.add(n_n)
                seen_cross_split_ngrams[sp].append(_char_ngrams(_gold_canonical_norm(rec["clean_text"]), 4))
                accepted[sp].append(rec)
                accepted_by_intent[sp][intent] += 1
        print(
            f"[p2] Resumed verified checkpoint (next_seq={next_seq}): "
            f"train={len(accepted['train'])}/{targets['train']}, "
            f"val={len(accepted['val'])}/{targets['val']}, "
            f"synth_test={len(accepted['synth_test'])}/{targets['synth_test']}"
        )

    def _checkpoint_all() -> None:
        for sp_name, fname in (
            ("train", "train.jsonl"),
            ("val", "val.jsonl"),
            ("synth_test", "synth_test.jsonl"),
        ):
            _atomic_write_jsonl(accepted[sp_name], out_dir / fname)
        _atomic_write_json(
            {
                "config_fingerprint": config_fingerprint,
                "config": config_sig_payload,
                "next_seq": next_seq,
                "total_generated": total_generated,
                "total_evaluated": total_evaluated,
                "counts": {k: len(v) for k, v in accepted.items()},
            },
            meta_path,
        )

    consecutive_zero_rounds = 0
    for round_idx in range(1, args.max_rounds + 1):
        deficits: Dict[str, Dict[str, int]] = {
            sp: {
                intent: max(0, intent_targets[sp][intent] - accepted_by_intent[sp][intent])
                for intent in INTENT_WEIGHTS.keys()
            }
            for sp in ("train", "val", "synth_test")
        }
        need_totals = {sp: sum(deficits[sp].values()) for sp in ("train", "val", "synth_test")}
        if sum(need_totals.values()) == 0:
            break

        oversample = args.oversample_factor if round_idx == 1 else max(1.8, args.oversample_factor)
        min_bucket = 4 if sum(targets.values()) <= 100 else 16
        batch_bps, next_seq = generate_scenario_blueprints_for_deficits(
            deficits=deficits,
            partitioner=partitioner,
            seed=args.seed + round_idx * 997 + next_seq,
            oversample_factor=oversample,
            round_idx=round_idx,
            seq_start=next_seq,
            min_open_bucket=min_bucket,
            phrasing_profile=phrasing_profile,
        )

        print(
            f"[p2] Round {round_idx}/{args.max_rounds}: generating {len(batch_bps)} candidates "
            f"(remaining need={need_totals})..."
        )
        round_added = 0
        for start in range(0, len(batch_bps), args.batch_size):
            chunk = batch_bps[start : start + args.batch_size]
            active_chunk = [
                bp for bp in chunk
                if accepted_by_intent[bp.split][bp.intent] < intent_targets[bp.split][bp.intent]
            ]
            if not active_chunk:
                continue

            chunk_registers: List[Optional[Tuple[str, str]]] = [
                _select_v2_register(bp, rng) if phrasing_profile == "v2" else None for bp in active_chunk
            ]
            prompts = [
                build_teacher_prompt(
                    bp,
                    asr_model.sample_exemplars(args.num_exemplars, rng),
                    phrasing_profile=phrasing_profile,
                    rng=rng,
                    register_override=reg_pair,
                )
                for bp, reg_pair in zip(active_chunk, chunk_registers)
            ]
            raw_outputs = backend.generate_batch(active_chunk, prompts)
            if len(raw_outputs) != len(active_chunk):
                raise RuntimeError(
                    f"Backend output length mismatch: expected {len(active_chunk)}, got {len(raw_outputs)}"
                )
            total_generated += len(raw_outputs)

            for bp, reg_pair, raw_item in zip(active_chunk, chunk_registers, raw_outputs):
                reg_name = reg_pair[0] if reg_pair is not None else "v1_default"
                register_generated[reg_name] += 1
                if isinstance(raw_item, tuple):
                    raw_out, finish_reason = raw_item
                else:
                    raw_out, finish_reason = str(raw_item), "stop"

                if accepted_by_intent[bp.split][bp.intent] >= intent_targets[bp.split][bp.intent]:
                    rejection_counts["bucket_already_full"] += 1
                    continue

                total_evaluated += 1
                if finish_reason != "stop":
                    rejection_counts[f"finish_reason:{finish_reason}"] += 1
                    continue

                parsed = parse_teacher_json(raw_out)
                rec, status = validate_and_finalize_record(
                    bp=bp,
                    parsed=parsed,
                    gold_guard=gold_guard,
                    asr_model=asr_model,
                    rng=rng,
                )
                if rec is None:
                    rejection_counts[status] += 1
                    continue
                if extra_guard is not None and (extra_guard.check(rec["clean_text"])[0] or extra_guard.check(rec["noisy_asr"])[0]):
                    rejection_counts["extra_dev_leakage_rejected"] += 1
                    continue

                c_norm = normalize_devanagari(rec["clean_text"])
                n_norm = normalize_devanagari(rec["noisy_asr"])
                # Cross-view deduplication: neither clean_text nor noisy_asr may collide with any existing text!
                if c_norm in seen_all_texts:
                    rejection_counts["duplicate_clean_text"] += 1
                    continue
                if n_norm in seen_all_texts:
                    rejection_counts["duplicate_noisy_asr"] += 1
                    continue

                cand_ng = _char_ngrams(_gold_canonical_norm(rec["clean_text"]), 4)
                near_dup = False
                if cand_ng:
                    for other_sp in ("train", "val", "synth_test"):
                        if other_sp == bp.split:
                            continue
                        for other_ng in seen_cross_split_ngrams[other_sp]:
                            if other_ng:
                                sim = len(cand_ng & other_ng) / float(len(cand_ng | other_ng))
                                if sim >= 0.82:
                                    near_dup = True
                                    break
                        if near_dup:
                            break
                if near_dup:
                    rejection_counts["cross_split_near_duplicate"] += 1
                    continue

                rec["phrasing_profile"] = phrasing_profile
                rec["phrasing_register"] = reg_name
                seen_ids.add(str(rec["id"]))
                seen_all_texts.add(c_norm)
                seen_all_texts.add(n_norm)
                seen_cross_split_ngrams[bp.split].append(cand_ng)
                accepted[bp.split].append(rec)
                accepted_by_intent[bp.split][bp.intent] += 1
                register_accepted[reg_name] += 1
                round_added += 1

            _checkpoint_all()
            print(
                f"  chunk {start + len(chunk)}/{len(batch_bps)} | "
                f"accepted: train={len(accepted['train'])}/{targets['train']}, "
                f"val={len(accepted['val'])}/{targets['val']}, "
                f"synth_test={len(accepted['synth_test'])}/{targets['synth_test']}"
            )

        if round_added == 0:
            consecutive_zero_rounds += 1
            print(f"[p2][WARN] Round {round_idx} made zero progress ({consecutive_zero_rounds}/2).")
            if consecutive_zero_rounds >= 2:
                break
        else:
            consecutive_zero_rounds = 0

    # ---- Hard Completeness & Leakage Verification Gate (NEVER publish incomplete/leaky data) ----
    _checkpoint_all()
    total_accepted = sum(len(v) for v in accepted.values())
    all_rows = accepted["train"] + accepted["val"] + accepted["synth_test"]
    mean_cer = (
        round(sum(float(r["noisy_vs_clean_cer"]) for r in all_rows) / max(1, len(all_rows)), 4)
        if all_rows
        else 0.0
    )

    gold_slot_tuples = getattr(gold_guard, "gold_slot_tuples", set())
    gold_slot_overlaps = 0
    for r in all_rows:
        slot_payload = {k: v for k, v in r["tool_call"].items() if k != "intent"}
        key = (str(r["intent"]), json.dumps(slot_payload, sort_keys=True, ensure_ascii=False))
        if key in gold_slot_tuples:
            gold_slot_overlaps += 1

    shortfalls: Dict[str, Any] = {}
    for sp in ("train", "val", "synth_test"):
        if len(accepted[sp]) != targets[sp]:
            shortfalls[sp] = {"accepted": len(accepted[sp]), "target": targets[sp]}
        for intent, tgt_n in intent_targets[sp].items():
            got_n = accepted_by_intent[sp][intent]
            if got_n != tgt_n:
                shortfalls[f"{sp}.{intent}"] = {"accepted": got_n, "target": tgt_n}

    report: Dict[str, Any] = {
        "complete": len(shortfalls) == 0,
        "backend": args.backend,
        "teacher_model": args.model_id if args.backend == "vllm" else "mock_offline",
        "teacher_model_revision": model_revision if args.backend == "vllm" else None,
        "phrasing_profile": phrasing_profile,
        "seed": args.seed,
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "targets": targets,
        "intent_targets": intent_targets,
        "counts": {k: len(v) for k, v in accepted.items()},
        "shortfalls": shortfalls,
        "total_generated": total_generated,
        "total_evaluated": total_evaluated,
        "total_accepted": total_accepted,
        "acceptance_rate": round(total_accepted / max(1, total_evaluated), 4),
        "overall_yield_rate": round(total_accepted / max(1, total_generated), 4),
        "rejection_counts": dict(rejection_counts.most_common()),
        "by_register": {
            reg: {
                "generated": int(register_generated[reg]),
                "accepted": int(register_accepted[reg]),
                "yield_rate": round(register_accepted[reg] / float(max(1, register_generated[reg])), 4),
            }
            for reg in sorted(set(register_generated.keys()) | set(register_accepted.keys()))
        },
        "by_intent": {
            split_name: dict(sorted(Counter(r["intent"] for r in rows).items()))
            for split_name, rows in accepted.items()
        },
        "by_difficulty": dict(sorted(Counter(r["difficulty"] for r in all_rows).items())),
        "noise_source_counts": dict(sorted(Counter(r["noise_source"] for r in all_rows).items())),
        "mean_noisy_vs_clean_cer": mean_cer,
        "disjoint_group_intents": sorted(DISJOINT_GROUP_INTENTS),
        "shared_domain_intents": sorted(SHARED_DOMAIN_INTENTS),
        "gold_leakage_checked_prompts": len(gold_guard.norm_prompts),
        "extra_exclude_sha256": extra_excl_sha256,
        "extra_exclude_checked_prompts": extra_excl_count,
        "v2_slot_counts": {
            "mandi_price_min_max": sum(1 for r in all_rows if r["tool_call"].get("price_type") in ("min", "max")),
            "mandi_price_last_week": sum(1 for r in all_rows if r["tool_call"].get("period") == "last_week"),
            "weather_event_omitted": sum(1 for r in all_rows if r["intent"] == "weather_forecast" and "event" not in r["tool_call"]),
            "govt_scheme_land_ha": sum(1 for r in all_rows if "land_ha" in r["tool_call"]),
            "govt_scheme_hp": sum(1 for r in all_rows if "hp" in r["tool_call"]),
            "govt_scheme_amount_lakh": sum(1 for r in all_rows if "amount_lakh" in r["tool_call"]),
            "crop_advisory_crop_age_days": sum(1 for r in all_rows if "crop_age_days" in r["tool_call"]),
        },
        "gold_slot_overlap_count": gold_slot_overlaps,
        "asr_error_profile": asr_model.stats,
    }

    if shortfalls:
        incomplete_path = out_dir / "incomplete_report.json"
        _atomic_write_json(report, incomplete_path)
        top_rej = dict(rejection_counts.most_common(8))
        raise RuntimeError(
            f"Phase P2 incomplete after {args.max_rounds} rounds; refusing publication. "
            f"Saved diagnostics to {incomplete_path}. Shortfalls={shortfalls} | TopRejections={top_rej}"
        )

    # Hard runtime checks (non-removable; never `assert`)
    all_ids = [str(r["id"]) for r in all_rows]
    if len(set(all_ids)) != len(all_ids):
        raise RuntimeError(
            f"Duplicate record IDs detected across P2 splits: total={len(all_ids)}, unique={len(set(all_ids))}"
        )

    split_all_texts = {
        k: {normalize_devanagari(r["clean_text"]) for r in rows}
        | {normalize_devanagari(r["noisy_asr"]) for r in rows}
        for k, rows in accepted.items()
    }
    split_groups = {
        k: {r["scenario_group"] for r in rows if r["intent"] in DISJOINT_GROUP_INTENTS}
        for k, rows in accepted.items()
    }
    # Reconstruct atomic (crop, mandi) pairs from ALL mandi_price tool calls (including compare_mandi / multi_crop!)
    split_atomic_mandi: Dict[str, Set[Tuple[str, str]]] = {}
    for k, rows in accepted.items():
        pairs_k: Set[Tuple[str, str]] = set()
        for r in rows:
            tc = r.get("tool_call") or {}
            if tc.get("intent") == "mandi_price":
                cs = [c.strip() for c in str(tc.get("crop", "")).split(",") if c.strip()]
                ms = [m.strip() for m in str(tc.get("mandi", "")).split(",") if m.strip()]
                for c in cs:
                    for m in ms:
                        if c in BASE_CROP_PRICES and m in MANDI_OFFSETS:
                            pairs_k.add((c, m))
        split_atomic_mandi[k] = pairs_k

    # Reconstruct semantic weather keys `(district, event or 'general')` alongside atomic mandi pairs (Codex B3!)
    split_weather_keys: Dict[str, Set[Tuple[str, str]]] = {}
    for k, rows in accepted.items():
        w_keys: Set[Tuple[str, str]] = set()
        for r in rows:
            tc = r.get("tool_call") or {}
            if tc.get("intent") == "weather_forecast":
                d_str = str(tc.get("district", "")).strip()
                ev_str = str(tc.get("event") or "general").strip()
                if d_str:
                    w_keys.add((d_str, ev_str))
        split_weather_keys[k] = w_keys

    for a, b in (("train", "val"), ("train", "synth_test"), ("val", "synth_test")):
        if not split_all_texts[a].isdisjoint(split_all_texts[b]):
            raise RuntimeError(f"Cross-split clean/noisy text overlap detected between {a} and {b}!")
        if not split_groups[a].isdisjoint(split_groups[b]):
            overlap_g = sorted(split_groups[a] & split_groups[b])[:5]
            raise RuntimeError(f"Cross-split scenario_group overlap between {a} and {b}: {overlap_g}")
        if not split_atomic_mandi[a].isdisjoint(split_atomic_mandi[b]):
            overlap_p = sorted(split_atomic_mandi[a] & split_atomic_mandi[b])[:5]
            raise RuntimeError(f"Cross-split atomic (crop, mandi) pair overlap between {a} and {b}: {overlap_p}")
        if not split_weather_keys[a].isdisjoint(split_weather_keys[b]):
            overlap_w = sorted(split_weather_keys[a] & split_weather_keys[b])[:5]
            raise RuntimeError(f"Cross-split semantic weather (district, event) overlap between {a} and {b}: {overlap_w}")

    for r in all_rows:
        bad_c, rc_reason = gold_guard.check(r["clean_text"])
        bad_n, rn_reason = gold_guard.check(r["noisy_asr"])
        if bad_c or bad_n:
            raise RuntimeError(
                f"Final Gold-100 leakage gate triggered on {r['id']}: clean={rc_reason}, noisy={rn_reason}"
            )
        if extra_guard is not None:
            ec, ec_reason = extra_guard.check(r["clean_text"])
            en, en_reason = extra_guard.check(r["noisy_asr"])
            if ec or en:
                raise RuntimeError(
                    f"Final extra-exclude (Dev-60) leakage gate triggered on {r['id']}: clean={ec_reason}, noisy={en_reason}"
                )

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    test_path = out_dir / "synth_test.jsonl"
    report_path = out_dir / "generation_report.json"
    _atomic_write_json(report, report_path)

    manifest = {
        "files": {
            p.name: {"sha256": _file_sha256(p), "bytes": p.stat().st_size}
            for p in (train_path, val_path, test_path, report_path)
        },
        "counts": report["counts"],
        "teacher_model": report["teacher_model"],
        "teacher_model_revision": report["teacher_model_revision"],
        "phrasing_profile": phrasing_profile,
        "seed": args.seed,
    }
    manifest_path = out_dir / "artifact_manifest.json"
    _atomic_write_json(manifest, manifest_path)

    print(f"\n✓ Phase P2 complete -> {out_dir}")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.push_to_hub:
        commit_oid = push_dataset_artifacts_to_hub(
            files=[train_path, val_path, test_path, report_path, manifest_path],
            hub_repo=args.hub_repo,
            private=not args.public_hub,
        )
        _atomic_write_json(
            {"hub_repo": args.hub_repo, "hub_commit_oid": commit_oid},
            out_dir / "hub_publish_receipt.json",
        )
        report["hub_commit_oid"] = commit_oid

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Phase P2 paired Clean + Noisy-ASR Marwari farmer dialogues."
    )
    parser.add_argument("--backend", choices=["mock", "vllm"], default="vllm")
    parser.add_argument(
        "--phrasing-profile",
        choices=["v1", "v2"],
        default="v1",
        help="Scenario/phrasing diversity profile (`v1` original P2; `v2` broader schema + 5-register phrasing).",
    )
    parser.add_argument("--model-id", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--model-revision", default=None, help="Pinned 40-char HF teacher model commit SHA.")
    parser.add_argument("--asr-errors-jsonl", default=None, help="Local heldout_val_asr_errors.jsonl path.")
    parser.add_argument("--asr-error-repo", default=DEFAULT_ASR_ERROR_REPO)
    parser.add_argument("--asr-error-file", default=DEFAULT_ASR_ERROR_FILE)
    parser.add_argument("--gold-jsonl", default=str(DEFAULT_GOLD_JSONL))
    parser.add_argument(
        "--extra-exclude-jsonl",
        default=None,
        help="Optional extra prompt JSONL (e.g., frozen Dev-60) excluded via leakage guard.",
    )
    parser.add_argument("--n-train", type=int, default=4500)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--n-synth-test", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--oversample-factor", type=float, default=1.30)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--num-exemplars", type=int, default=4)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from existing per-chunk JSONL checkpoints.")
    parser.add_argument("--output-dir", default="outputs/p2_synth_farmer")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-repo", default=DEFAULT_OUTPUT_HUB_REPO)
    parser.add_argument("--public-hub", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_synth_pipeline(parse_args())
