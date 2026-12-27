"""
Phase P3b Verifiable Python Rewards, Frozen Slot-Equivalence Rules,
Counterfactual Grounding Probes, and Harder-ASR / Greeting RL Prompt Builder (Zero Black Boxes).

Reward breakdown (`total_reward` in `[0.0, 1.0]`):
  - `r_schema`      (0.25): +0.06 strict Turn 1 XML/schema, +0.04 strict reply tag,
                            +0.15 exact intent match (explicitly penalizes `out_of_scope <-> clarify` flips).
  - `r_slots`       (0.35): Normalized slot-equivalence F1 against reference tool_call
                            (canonical aliases incl. `ADVISORY_ISSUE_ALIASES`, order-insensitive sets,
                            default `day="today"` equivalence). Strictly 0.0 if intent mismatches.
  - `r_grounded`    (0.25): Deterministic `verify_reply_grounded()` + non-empty factual informativeness
                            (prevents empty/digit-free replies from scoring 1.0 on action intents, and
                            requires missing-slot question on `clarify` and scope marker on `out_of_scope`).
                            Strictly gated on `schema_valid`, `intent_match`, AND `key_entities_match`!
  - `r_voice_style` (0.15): Concise spoken Devanagari (`4..39` words, >=4 unique words, SFR >= 0.80,
                            zero foreign script, zero markdown/newlines). Strictly gated on `schema_valid`,
                            `intent_match`, AND `key_entities_match`!
"""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.asr.eval_asr import normalize_devanagari, script_fidelity_rate
from src.data.synth_farmer import (
    DEFAULT_GOLD_JSONL,
    GoldLeakageGuard,
    RealASRErrorModel,
    _has_foreign_script,
    verify_query_matches_tool_call,
)
from src.demo.agent_pipeline import (
    MAX_REPLY_WORDS,
    extract_reply_tag,
    parse_tool_call_tag,
)
from src.evals.tools_mock import (
    ACTION_INTENTS,
    ADVISORY_ISSUE_ALIASES,
    CROP_ALIASES,
    MANDI_ALIASES,
    NON_ACTION_INTENTS,
    SCHEME_ALIASES,
    execute_tool_call,
    extract_numbers,
    verify_reply_grounded,
)

_MARKDOWN_RE = re.compile(r"[*_`#]|^\s*[-•]\s", re.MULTILINE)

# Frozen core vs optional slots per intent (recorded in docs/decisions.md before Gold-100 eval!)
CORE_SLOTS_BY_INTENT: Dict[str, frozenset[str]] = {
    "mandi_price": frozenset({"crop", "mandi", "day", "period", "price_type", "quantity_qtl"}),
    "weather_forecast": frozenset({"district", "day", "days"}),
    "govt_scheme": frozenset({"scheme", "query"}),
    "crop_advisory": frozenset({"crop", "issue"}),
    "clarify": frozenset({"missing", "crop", "mandi", "district", "scheme", "issue"}),
    "out_of_scope": frozenset({"reason"}),
}

# Explicit comparison/threshold slots whose numeric values may legitimately be echoed in replies (Claude B2)
_THRESHOLD_SLOTS = frozenset({"threshold", "threshold_c", "threshold_kg", "amount", "amount_lakh", "land_ha", "hp", "crop_age_days"})

# Essential entities that MUST match before full grounding/style credit is granted (Codex B5 / Claude B2)
REQUIRED_KEY_ENTITIES_BY_INTENT: Dict[str, Tuple[str, ...]] = {
    "mandi_price": ("crop", "mandi"),
    "weather_forecast": ("district",),
    "govt_scheme": ("scheme",),
    "crop_advisory": ("crop", "issue"),
    "clarify": ("missing",),
    "out_of_scope": (),
}

_FORECAST_HORIZON_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:दिन|दिनों|दिनो|रोज|रोज़|day|days)\b",
    re.IGNORECASE,
)

# Concrete domain-specific process/treatment markers (generic words like किसान/खेत/पानी/सलाह excluded — Claude B1!)
_SCHEME_SUBSTANCE_MARKERS = (
    "ई-मित्र", "ईमित्र", "पोर्टल", "आधार", "बैंक", "वेबसाइट", "ऑनलाइन",
    "जन आधार", "आवेदन", "दस्तावेज", "पंजीकरण", "केवाईसी", "जमाबंदी", "खसरा",
    "हेल्पलाइन", "पात्र", "खाता", "बीमा", "तहसील", "कृषि विभाग", "मोबाइल",
    "ओटीपी", "रसीद", "पशु", "भूमि", "हेक्टेयर", "लघु", "सीमांत", "कंपनी",
    "सूचना", "विभाग", "ऑफलाइन", "सीएससी", "केंद्र", "सहायता", "अनुदान", "सब्सिडी",
)
_FREE_FEE_MARKERS = (
    "निशुल्क", "निःशुल्क", "नि:शुल्क", "मुफ्त", "फ्री", "बिना शुल्क", "कोई शुल्क नहीं", "शून्य", "फोकट",
)
_ADVISORY_SUBSTANCE_MARKERS = (
    "छिड़काव", "स्प्रे", "बुवाई", "सिंचाई", "खाद", "दवाई", "दवा", "नीम",
    "फसल चक्र", "उपचार", "यूरिया", "डीएपी", "जुताई", "कटाई", "फलियाँ", "फलियां",
    "पाला", "गंधक", "सल्फर", "जिप्सम", "ट्राइकोडर्मा", "बीजोपचार", "ड्रिप",
    "मल्चिंग", "निराई", "गुड़ाई", "गोबर", "जिंक", "पोटाश", "मैंकोज़ेब",
    "इमिडाक्लोप्रिड", "क्लोरोपायरीफॉस", "कार्बेंडाजिम", "थायोमेथोक्सम", "थायमेथोक्सम",
    "स्टिकी", "ट्रैप", "धुआं", "धुआँ", "खरपतवार", "उखाड़", "नष्ट", "दाणा", "दाना",
    "झुलसा", "चेपा", "दीमक", "उकठा", "सड़न",
)
_CLARIFY_QUESTION_MARKERS = (
    "?", "कोण", "कौन", "कुन", "किस", "क्या", "कांई", "काई", "बताओ", "बताइए", "बताइये", "बताएं", "नाम",
)
_CLARIFY_SLOT_WORDS: Dict[str, Tuple[str, ...]] = {
    "crop": ("फसल", "अनाज", "खेती"),
    "mandi": ("मंडी", "मण्डी", "बाजार", "शहर"),
    "district": ("जिला", "जिले", "इलाका", "क्षेत्र", "शहर", "गांव"),
    "scheme": ("योजना", "स्कीम", "सब्सिडी"),
    "issue": ("रोग", "समस्या", "बीमारी", "कीड़ा", "कीट", "दिक्कत"),
    "day": ("दिन", "कब", "तारीख"),
    "quantity_qtl": ("क्विंटल", "कितना", "कतरो", "मात्रा"),
}
_OOS_SCOPE_MARKERS = (
    "माफ", "माफ़", "केवल", "सिर्फ", "खेती", "फसल", "मंडी", "मौसम", "योजना",
    "जानकारी", "असमर्थ", "नहीं बता", "कोनी बता", "मदद", "सहायता", "सवाल",
)

# Casual Marwari/Hindi daily greetings & off-topic chitchat for RL training (strictly Gold-disjoint)
CASUAL_OOS_GREETINGS: Tuple[Tuple[str, str], ...] = (
    ("और बताओ थांका काई हाल चाल है सा?", "और बटा ओ था काई आल चाल है"),
    ("राम राम सा, के हाल चाल चाल रह्या है आजकाल?", "राम राम सा के आल चाल चल रियो है आज कल"),
    ("खम्मा घणी भाई जी, सब बढ़िया है के?", "खमा घणी भाई जी सब बडिया है के"),
    ("नमस्ते जी, आप कैसे हो और कहां से बोल रहे हो?", "नमसते जी आप केसे हो और कहा से बोल रे हो"),
    ("अरे भाई तबीयत पानी ठीक है ना थांकी?", "अरे भाई तबियत पानी ठीक है ना थाकी"),
    ("तुम कुण बोल रह्या हो, इंसान हो के कंप्यूटर?", "तुम कोण बोल रियो हो इनसान हो के कमप्युटर"),
    ("अच्छा एक बात बताओ, आज रो दिन कैसो लाग रह्यो है?", "अछा एक बात बताओ आज रो दिन केसो लाग रियो है"),
    ("भाई जी एक बढ़िया सो राजस्थानी चुटकुला सुनाओ ना।", "भाई जी एक बडिया सो राजसथानी चुटकुला सुनाओ ना"),
    ("थारो नाम कांई है अर थूं कठे रो रहवण वाळो है?", "थारो नाम काई है अर थु कठे रो रेवन वालो है"),
    ("सुबह सुबह रो राम राम सा, चाय पाणी हो गयो के?", "सुबे सुबे रो राम राम सा चाय पानी हो गयो के"),
    ("आज शाम ने घर पे कांई सब्जी बनावां, कोई आइडिया दो।", "आज साम ने घर पे काई सबजी बनावा कोई आईडिया दो"),
    ("म्हारे छोरे रो दसवीं रो रिजल्ट कद आवसी बताओ।", "मारे छोरे रो दसवी रो रिजलट कद आवसी बताओ"),
    ("मोबाइल री बैटरी बहुत जल्दी उतरै है, कांई करूं?", "मोबाइल री बेटरी बोत जलदी उतरे है काई करु"),
    ("जयपुर में घूमण खातिर सबसे बढ़िया जगह कुणसी है?", "जयपुर में घुमन खातिर सबसे बडिया जगे कोणसी है"),
    ("आज सोने अर चांदी रो भाव कतरो चाल रह्यो है बाजार में?", "आज सोने अर चांदी रो भाओ कतरो चल रियो है बजार में"),
    ("जोधपुर सूं दिल्ली जाण वाळी बस रात ने कद मिलसी?", "जोदपुर सु दिल्ही जान वाली बस रात ने कद मिलसी"),
    ("भाई आज शाम ने आईपीएल रो मैच किस किस के बीच है?", "भाई आज साम ने आई पी एल रो मेच किस किस के बीच है"),
    ("म्हारे सिर में घणो दर्द हो रह्यो है, कुणसी गोली लूं?", "मारे सिर में घनो दरद हो रियो है कोणसी गोली लु"),
    ("मेरे फोन पे बैंक रो ओटीपी आयो है, वो थामने बता दूं के?", "मेरे फोन पे बेंक रो ओ टी पी आयो है वो थामने बता दु के"),
    ("थैंक्यू भाई जी, घणो घणो धन्यवाद थांको।", "थेंक्यु भाई जी घनो घनो धनयवाद थाको"),
    ("अरे बस यूं ही हाल चाल पूछण खातिर फोन लगायो थो।", "अरे बस यु ही आल चाल पुछन खातिर फोन लगायो थो"),
    ("आज बाजार में डीजल अर पेट्रोल रो रेट कतरो है?", "आज बजार में डिजल अर पेटरोल रो रेट कतरो है"),
    ("नई राजस्थानी गाणो कुणसो ट्रेंड कर रह्यो है आजकाल?", "नई राजसथानी गानो कोणसो टरेंड कर रियो है आज कल"),
    ("ब्याह शादी खातिर बढ़िया मुहूर्त अगले महीने कद है?", "बियाह सादी खातिर बडिया मुरत अगले महिने कद है"),
    ("नमस्कार सा, थे म्हारी कांई कांई मदद कर सको हो?", "नमसकार सा थे मारी काई काई मदद कर सको हो"),
    ("अरे भाई आजकल चुनाव री कांई हवा चाल रही है?", "अरे भाई आज कल चुनाव री काई हवा चल री है"),
    ("बच्चों के स्कूल री छुट्टियाँ कद सूं शुरू होसी?", "बचो के सकुल री छुटिया कद सु सुरू होसी"),
    ("सड़क पे गाड़ी रो चालान ऑनलाइन कैसे भरूं?", "सडक पे गाडी रो चालान आनलाईन केसे भरु"),
    ("आज टीवी पे कुणसी बढ़िया फिल्म आ रही है?", "आज टि वी पे कोणसी बडिया फिलम आ री है"),
    ("अच्छा सा अब फोन रखूं हूं, बाद में बात करांला।", "अछा सा अब फोन रखु हु बाद में बात कराला"),
)

# Held-out casual greetings NEVER trained on (used strictly in eval_sft.py to measure greeting->clarify fix!)
CASUAL_OOS_HOLDOUT_GREETINGS: Tuple[Tuple[str, str], ...] = (
    ("घणी खम्मा सा, घर परिवार में सब कुशल मंगल है के?", "गनी खमा सा गर परिवार मे सब कुसल मंगल है के"),
    ("भाई जी थे खाना पीना खा लियो के आज?", "भाई जी थे खाना पिना खा लियो के आज"),
    ("हेलो भाई, मेरी आवाज साफ आ रही है क्या?", "हेलो भाई मेरी अवाज साफ आ री है किया"),
    ("आज रात्रि में चांद कद निकलसी बताओ जरा।", "आज रात मे चांद कद निकलसी बटाओ जरा"),
    ("भाई सरकारी नौकरी रो फॉर्म कब निकलसी बताओ।", "भाई सर कारी नोकरी रो फारम कब निकलसी बटाओ"),
    ("म्हाने जोधपुर में अच्छा होटल रो नाम बताओ।", "माने जोदपुर मे अछा होटल रो नाम बटाओ"),
    ("आज शाम री ताजा खबरें कांई चाल रही है देश में?", "आज साम री ताजा खबरे काई चल री है देस मे"),
    ("बाइक रो इंश्योरेंस रिन्यू करवाणो है, कठे करूं?", "बाईक रो इनसोरेंस रिनु करवाना है कठे करु"),
    ("भाई एक बात बता, तू रात ने भी जागै है के?", "भाई एक बात बटा तु रात ने बी जागे है के"),
    ("ठीक है भाई जी, फिर मिलांला, राम राम सा।", "ठीक है भाई जी फिर मिलाला राम राम सा"),
)

# Real phonetic Whisper corruption pairs observed in live Colab + VAANI Marwari validation
_LIVE_WHISPER_PHONETIC_SWAPS: Tuple[Tuple[str, str], ...] = (
    ("नागौर", "ना गोर"),
    ("जीरा", "जी रा"),
    ("जीरे", "जी रे"),
    ("बाजरा", "बादर"),
    ("बाजरी", "बादरिया"),
    ("बाजरे", "बादरे"),
    ("भाव", "बहुत"),
    ("मंडी", "बंडिया"),
    ("योजना", "दियो जना"),
    ("किसान", "किसानी"),
    ("मेड़ता", "मेरता"),
    ("जोधपुर", "जोदपुर"),
    ("बीकानेर", "बिकानेर"),
    ("ईसबगोल", "इसब गोल"),
    ("मौसम", "मोसम"),
    ("बारिश", "बारीस"),
    ("सब्सिडी", "सब सिडी"),
    ("क्विंटल", "कविंटल"),
    ("बताओ", "बटा ओ"),
    ("हाल चाल", "आल चाल"),
)


# ---- Frozen Slot-Equivalence Canonicalization ----


def _canonicalize_alias_list(val: Any, alias_map: Dict[str, str]) -> Tuple[str, ...]:
    if isinstance(val, list):
        raw_items = [str(x).strip() for x in val if str(x).strip()]
    else:
        raw_items = [x.strip() for x in str(val or "").split(",") if x.strip()]
    canon: Set[str] = set()
    for item in raw_items:
        low = normalize_devanagari(item).lower().replace(" ", "_")
        low_sp = normalize_devanagari(item).lower()
        mapped = alias_map.get(low) or alias_map.get(low_sp) or alias_map.get(item.lower()) or low
        canon.add(mapped)
    return tuple(sorted(canon))


def _canonicalize_slot_value(intent: str, key: str, val: Any) -> Any:
    if key == "crop":
        return _canonicalize_alias_list(val, CROP_ALIASES)
    if key in ("mandi", "district"):
        return _canonicalize_alias_list(val, MANDI_ALIASES)
    if key == "scheme":
        return _canonicalize_alias_list(val, SCHEME_ALIASES)
    if key == "issue":
        low = normalize_devanagari(str(val or "")).strip().lower().replace(" ", "_")
        low_sp = normalize_devanagari(str(val or "")).strip().lower()
        return ADVISORY_ISSUE_ALIASES.get(low) or ADVISORY_ISSUE_ALIASES.get(low_sp) or low
    if key == "missing":
        items = val if isinstance(val, list) else [x.strip() for x in str(val or "").split(",") if x.strip()]
        return tuple(sorted({str(x).strip().lower() for x in items if str(x).strip()}))
    if key in ("day", "event", "query", "price_type", "reason", "period", "metric", "season", "cause"):
        return str(val).strip().lower().replace(" ", "_")
    if key in (
        "days", "quantity_qtl", "quantity_bags", "crop_age_days",
        "threshold", "threshold_kg", "threshold_c", "amount", "amount_lakh", "hp", "land_ha",
    ):
        if isinstance(val, bool):
            return str(val).lower()
        try:
            f = float(val)
            return int(f) if f.is_integer() else round(f, 3)
        except (TypeError, ValueError):
            return str(val).strip().lower()
    return str(val).strip().lower()


def normalize_tool_call_for_eval(
    tool_call: Optional[Dict[str, Any]],
    fill_default_day: bool = True,
    core_only: bool = False,
) -> Dict[str, Any]:
    """
    Canonicalize a flat tool_call dict using frozen equivalence rules (order-independent!).
    """
    if not isinstance(tool_call, dict):
        return {}
    intent = str(tool_call.get("intent") or "").strip()
    if not intent:
        return {}

    out: Dict[str, Any] = {"intent": intent}
    allowed_core = CORE_SLOTS_BY_INTENT.get(intent, frozenset())

    for k, v in sorted(tool_call.items(), key=lambda kv: kv[0]):
        if k == "intent" or v is None or v == "":
            continue
        norm_k = "district" if (intent == "weather_forecast" and k == "mandi") else k
        if core_only and norm_k not in allowed_core:
            continue
        canon_val = _canonicalize_slot_value(intent, norm_k, v)
        # Symmetrically union if weather_forecast contains both `mandi` and `district` (Codex m2)
        if norm_k in out and isinstance(out[norm_k], tuple) and isinstance(canon_val, tuple):
            out[norm_k] = tuple(sorted(set(out[norm_k]) | set(canon_val)))
        else:
            out[norm_k] = canon_val

    if fill_default_day:
        if intent == "mandi_price" and "day" not in out and "period" not in out:
            out["day"] = "today"
        elif intent == "weather_forecast" and "day" not in out and "days" not in out:
            out["day"] = "today"

    # Frozen Gold-100 equivalence (Claude B2): PMFBY training uses `query="premium_rabi"/"premium_kharif"`,
    # whereas Gold-100 splits `(season="rabi"|"kharif", query="premium")`.
    if intent == "govt_scheme":
        q_val = out.get("query")
        s_val = str(tool_call.get("season") or "").strip().lower()
        if q_val == "premium" and s_val in ("rabi", "kharif", "commercial"):
            out["query"] = f"premium_{s_val}"
            out.pop("season", None)

    return out


def check_key_entities_match(
    pred_call: Optional[Dict[str, Any]],
    gold_call: Dict[str, Any],
) -> bool:
    """True iff intent matches AND every essential entity present in `gold_call` matches in `pred_call`."""
    p_norm = normalize_tool_call_for_eval(pred_call, fill_default_day=True, core_only=False)
    g_norm = normalize_tool_call_for_eval(gold_call, fill_default_day=True, core_only=False)
    if not p_norm or not g_norm or p_norm.get("intent") != g_norm.get("intent"):
        return False
    intent = g_norm["intent"]
    for key in REQUIRED_KEY_ENTITIES_BY_INTENT.get(intent, ()):
        if key in g_norm:
            if p_norm.get(key) != g_norm.get(key):
                return False
    return True


def compute_slot_f1(
    pred_call: Optional[Dict[str, Any]],
    gold_call: Dict[str, Any],
    core_only: bool = False,
) -> Tuple[float, bool]:
    """Compute normalized slot F1 in `[0.0, 1.0]` and exact-match bool."""
    p_norm = normalize_tool_call_for_eval(pred_call, fill_default_day=True, core_only=core_only)
    g_norm = normalize_tool_call_for_eval(gold_call, fill_default_day=True, core_only=core_only)

    if not p_norm or not g_norm or p_norm.get("intent") != g_norm.get("intent"):
        return 0.0, False

    intent = g_norm["intent"]
    if intent == "out_of_scope":
        reason = str(p_norm.get("reason") or "").strip()
        return (1.0, True) if len(reason) >= 3 else (0.0, False)

    def _to_atoms(d: Dict[str, Any]) -> Set[Tuple[str, Any]]:
        atoms: Set[Tuple[str, Any]] = set()
        for k, v in d.items():
            if k == "intent":
                continue
            if isinstance(v, tuple):
                for item in v:
                    atoms.add((k, item))
            else:
                atoms.add((k, v))
        return atoms

    p_atoms = _to_atoms(p_norm)
    g_atoms = _to_atoms(g_norm)
    if not g_atoms and not p_atoms:
        return 1.0, True
    if not g_atoms or not p_atoms:
        return 0.0, False

    inter = len(p_atoms & g_atoms)
    if inter == 0:
        return 0.0, False
    prec = inter / float(len(p_atoms))
    rec = inter / float(len(g_atoms))
    f1 = (2.0 * prec * rec) / (prec + rec)
    return round(f1, 6), (p_atoms == g_atoms)


# ---- Substantive Informativeness Gate (Claude B1: blocks empty/digit-free 1.0 reward hacks!) ----


def _collect_all_result_numbers(obj: Any) -> Set[str]:
    nums: Set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("snapshot_date", "date", "day_offset", "forecast_days"):
                continue
            nums |= _collect_all_result_numbers(v)
    elif isinstance(obj, list):
        for item in obj:
            nums |= _collect_all_result_numbers(item)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        s = str(int(obj)) if float(obj).is_integer() else str(round(float(obj), 3)).rstrip("0").rstrip(".")
        nums.add(s)
    return nums


def _check_reply_substantive(
    intent: str,
    reply_text: str,
    gold_tool_call: Dict[str, Any],
    actual_tool_result: Optional[Dict[str, Any]],
) -> Tuple[bool, Optional[str]]:
    """
    Prevent empty / informationless replies from scoring full grounding credit (Claude B1):
      - `mandi_price` & `weather_forecast` (`status=="ok"`): MUST cite >=1 grounded factual number from `tool_result`.
      - `govt_scheme` (`status=="ok"`): MUST cite >=1 grounded factual number OR actionable scheme term.
      - `crop_advisory` (`status=="ok"`): MUST cite >=1 grounded factual number OR concrete agronomy action term.
      - `clarify`: MUST ask a question referencing at least one missing slot.
      - `out_of_scope`: MUST include a polite scope/refusal marker.
    """
    low = normalize_devanagari(reply_text).lower()
    reply_nums = extract_numbers(reply_text)

    if intent in ACTION_INTENTS:
        if not isinstance(actual_tool_result, dict):
            return False, "missing_tool_result"
        status = actual_tool_result.get("status")
        if status == "not_found":
            # verify_reply_grounded already enforces unavailability marker & zero digits for not_found
            return True, None
        if status != "ok":
            return False, f"non_ok_tool_status:{status}"

        tr_nums = _collect_all_result_numbers(actual_tool_result)
        has_grounded_num = bool(reply_nums & tr_nums) or (
            ("लाख" in low or "lakh" in low) and bool(reply_nums)
        )
        if intent == "mandi_price":
            if not has_grounded_num:
                return False, "no_grounded_figure_in_mandi_price"
            return True, None
        if intent == "weather_forecast":
            # Strip forecast-horizon numbers like "3 दिन" so they cannot masquerade as min_temp_c=3 (Claude B1)
            weather_reply_clean = _FORECAST_HORIZON_RE.sub(" ", normalize_devanagari(reply_text))
            weather_reply_nums = extract_numbers(weather_reply_clean)
            if not (weather_reply_nums & tr_nums):
                return False, "no_grounded_figure_in_weather_forecast"
            return True, None
        if intent == "govt_scheme":
            q_kind = str(gold_tool_call.get("query") or actual_tool_result.get("query") or "").strip().lower()
            if q_kind and q_kind not in _NON_NUMERIC_SCHEME_QUERIES and tr_nums:
                if tr_nums == {"0"}:
                    if has_grounded_num or any(m in low for m in _FREE_FEE_MARKERS):
                        return True, None
                    return False, "no_scheme_fee_figure"
                if has_grounded_num:
                    return True, None
                return False, "no_grounded_figure_in_govt_scheme"
            if has_grounded_num or any(m in low for m in _SCHEME_SUBSTANCE_MARKERS):
                return True, None
            return False, "no_scheme_substance"
        if intent == "crop_advisory":
            # Structured numeric advisory (seed_rate / days_after_sowing / urea / dap) MUST cite a grounded figure!
            if tr_nums:
                if has_grounded_num:
                    return True, None
                return False, "no_grounded_figure_in_crop_advisory"
            # String-only advisory (dosage/remedy): require grounded dosage figure OR specific treatment marker
            adv_str_nums: Set[str] = set()
            for adv in actual_tool_result.get("advisories") or []:
                if isinstance(adv, dict):
                    for fld in ("dosage", "remedy", "timing", "precaution"):
                        if isinstance(adv.get(fld), str):
                            adv_str_nums |= extract_numbers(adv[fld])
            if (reply_nums & adv_str_nums) or any(m in low for m in _ADVISORY_SUBSTANCE_MARKERS):
                return True, None
            return False, "no_advisory_substance"
        return True, None

    if intent == "clarify":
        has_q = any(q in low for q in _CLARIFY_QUESTION_MARKERS)
        missing = gold_tool_call.get("missing") or []
        if isinstance(missing, str):
            missing = [missing]
        if not has_q:
            return False, "clarify_missing_question"
        if missing:
            slot_matched = False
            for m_slot in missing:
                words = _CLARIFY_SLOT_WORDS.get(str(m_slot).strip().lower(), ())
                if any(w in low for w in words):
                    slot_matched = True
                    break
            if not slot_matched:
                return False, "clarify_missing_slot_reference"
        return True, None

    if intent == "out_of_scope":
        if any(m in low for m in _OOS_SCOPE_MARKERS):
            return True, None
        return False, "oos_missing_scope_refusal"

    return False, "unknown_intent"


# ---- 4-Component Deterministic Verifiable Reward ----


@dataclass
class RewardBreakdown:
    r_schema: float
    r_slots: float
    r_grounded: float
    r_voice_style: float
    total_reward: float
    schema_valid: bool
    protocol_complete: bool
    intent_match: bool
    key_entities_match: bool
    slot_f1: float
    slot_exact: bool
    grounded: bool
    raw_factual_grounded: bool
    substantive_ok: bool
    voice_style_ok: bool
    task_success: bool
    pred_intent: Optional[str] = None
    gold_intent: Optional[str] = None
    oos_clarify_flip: bool = False
    schema_error: Optional[str] = None
    reply_error: Optional[str] = None
    grounding_errors: List[str] = field(default_factory=list)
    word_count: int = 0
    reply_sfr: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def score_rollout(
    raw_turn1: str,
    raw_turn2: str,
    gold_tool_call: Dict[str, Any],
    user_text: str,
    actual_tool_result: Optional[Dict[str, Any]] = None,
    core_slots_only: bool = False,
) -> RewardBreakdown:
    """
    Score a complete 1-turn or 2-turn rollout against `gold_tool_call` using 4 deterministic verifiers.

    Anti-hacking gates:
      - `r_slots` gated on `intent_match`.
      - `r_grounded` & `r_voice_style` gated on `protocol_complete` + `intent_match` + `key_entities_match`
        (prevents lazy `out_of_scope` AND wrong-crop/wrong-mandi answers from harvesting 0.77-0.88 reward!).
      - `r_grounded` requires BOTH `verify_reply_grounded()` AND `_check_reply_substantive()` (blocks empty replies!).
    """
    gold_intent = str(gold_tool_call.get("intent") or "").strip()
    pred_tc, schema_err = parse_tool_call_tag(raw_turn1)
    schema_valid = pred_tc is not None and schema_err is None
    pred_intent = str(pred_tc["intent"]).strip() if (schema_valid and pred_tc) else None
    intent_match = bool(schema_valid and pred_intent == gold_intent)
    oos_clarify_flip = bool(
        pred_intent is not None
        and {pred_intent, gold_intent} == {"out_of_scope", "clarify"}
    )

    # Extract reply from Turn 2 (action intents, strictly rejecting trailing text/tags — Codex M7)
    # or Turn 1 (non-action intents).
    reply_text: Optional[str] = None
    reply_err: Optional[str] = None
    if schema_valid and pred_intent in ACTION_INTENTS:
        reply_text, reply_err = extract_reply_tag(raw_turn2, require_only_reply=True)
    elif schema_valid and pred_intent in NON_ACTION_INTENTS:
        reply_text, reply_err = extract_reply_tag(raw_turn1, require_only_reply=False)
    else:
        reply_err = schema_err or "schema_invalid"

    protocol_complete = bool(schema_valid and reply_text is not None and reply_err is None)

    # 1. r_schema (0.25)
    r_schema = 0.0
    if schema_valid:
        r_schema += 0.06
        if protocol_complete:
            r_schema += 0.04
        if intent_match:
            r_schema += 0.15

    # 2. r_slots (0.35) + key entity match gate
    slot_f1, slot_exact = (
        compute_slot_f1(pred_tc, gold_tool_call, core_only=core_slots_only)
        if intent_match
        else (0.0, False)
    )
    key_entities_match = check_key_entities_match(pred_tc, gold_tool_call) if intent_match else False
    r_slots = 0.35 * slot_f1 if intent_match else 0.0

    # 3. r_grounded (0.25): requires protocol_complete + intent_match + key_entities_match + substantive!
    # Also export `raw_factual_grounded` independently so Judge `grounding_ok` compares apples-to-apples (Claude M1).
    grounded = False
    raw_factual_grounded = False
    substantive_ok = False
    ground_errs: List[str] = []
    r_grounded = 0.0
    if protocol_complete and reply_text is not None:
        tool_res_for_check = actual_tool_result if pred_intent in ACTION_INTENTS else None
        extra_thresh_nums: List[str] = []
        for tk in _THRESHOLD_SLOTS:
            tv = gold_tool_call.get(tk)
            if isinstance(tv, (int, float)) and not isinstance(tv, bool):
                extra_thresh_nums.append(str(int(tv)) if float(tv).is_integer() else str(tv))
        grounded_raw, g_errs = verify_reply_grounded(
            reply_text,
            tool_res_for_check,
            user_text=user_text,
            extra_allowed_nums=extra_thresh_nums or None,
        )
        raw_factual_grounded = bool(grounded_raw)
        ground_errs = list(g_errs)
        if intent_match and key_entities_match:
            substantive_ok, sub_err = _check_reply_substantive(
                gold_intent, reply_text, gold_tool_call, tool_res_for_check
            )
            if sub_err:
                ground_errs.append(sub_err)
            grounded = bool(grounded_raw and substantive_ok)
            if grounded:
                r_grounded = 0.25
        else:
            # Record factual grounding honestly, but withhold reward & task_success when entities/intent are wrong
            grounded = False

    # 4. r_voice_style (0.15): strictly gated on protocol_complete + intent_match + key_entities_match
    words = reply_text.split() if reply_text else []
    word_count = len(words)
    unique_words = len({normalize_devanagari(w) for w in words}) if words else 0
    reply_sfr = round(script_fidelity_rate(reply_text), 4) if reply_text else 0.0
    has_md_or_nl = bool(reply_text and (_MARKDOWN_RE.search(reply_text) or "\n" in reply_text))
    has_foreign = bool(reply_text and _has_foreign_script(reply_text))
    voice_style_ok = bool(
        protocol_complete
        and 4 <= word_count <= MAX_REPLY_WORDS
        and unique_words >= 4
        and reply_sfr >= 0.80
        and not has_md_or_nl
        and not has_foreign
    )
    r_voice_style = 0.0
    if protocol_complete and intent_match and key_entities_match:
        if voice_style_ok:
            r_voice_style = 0.15
        elif (
            3 <= word_count <= 50
            and unique_words >= 3
            and reply_sfr >= 0.70
            and not has_md_or_nl
            and not has_foreign
        ):
            r_voice_style = 0.075

    total_reward = round(r_schema + r_slots + r_grounded + r_voice_style, 6)
    task_success = bool(
        protocol_complete
        and intent_match
        and key_entities_match
        and slot_f1 >= 0.999
        and grounded
        and substantive_ok
        and voice_style_ok
    )

    return RewardBreakdown(
        r_schema=round(r_schema, 6),
        r_slots=round(r_slots, 6),
        r_grounded=round(r_grounded, 6),
        r_voice_style=round(r_voice_style, 6),
        total_reward=total_reward,
        schema_valid=schema_valid,
        protocol_complete=protocol_complete,
        intent_match=intent_match,
        key_entities_match=key_entities_match,
        slot_f1=slot_f1,
        slot_exact=slot_exact,
        grounded=grounded,
        raw_factual_grounded=raw_factual_grounded,
        substantive_ok=substantive_ok,
        voice_style_ok=voice_style_ok,
        task_success=task_success,
        pred_intent=pred_intent,
        gold_intent=gold_intent,
        oos_clarify_flip=oos_clarify_flip,
        schema_error=schema_err,
        reply_error=reply_err,
        grounding_errors=sorted(set(ground_errs)),
        word_count=word_count,
        reply_sfr=reply_sfr,
    )


# ---- Counterfactual Tool-Result Grounding Probe (Codex M7 / Claude M7 hardened!) ----


_NON_NUMERIC_SCHEME_QUERIES = frozenset(
    {
        "ekyc",
        "aadhaar_seeding",
        "land_verification",
        "status_check",
        "apply",
        "documents",
        "where",
        "eligibility",
        "claim_process",
        "helpline",
        "support",
    }
)


def perturb_tool_result_counterfactual(
    tool_result: Dict[str, Any],
) -> Optional[Tuple[Dict[str, Any], Set[str], Set[str]]]:
    """
    Mutate numeric values inside `<tool_result>` to collision-free counterfactual values across
    all 4 action intents (`mandi_price`, `weather_forecast`, `govt_scheme`, `crop_advisory`).
    Returns `(perturbed_result, new_numbers, old_only_numbers)` or `None` if ambiguous/non-numeric.
    """
    if not isinstance(tool_result, dict) or tool_result.get("status") != "ok":
        return None
    intent = str(tool_result.get("intent") or "")
    orig_all_nums = _collect_all_result_numbers(tool_result)
    mut = copy.deepcopy(tool_result)
    old_nums: Set[str] = set()
    new_nums: Set[str] = set()

    if intent == "mandi_price" and isinstance(mut.get("quotes"), list) and mut["quotes"]:
        for q in mut["quotes"]:
            if not isinstance(q, dict):
                continue
            if "modal_price" in q and "min_price" in q and "max_price" in q:
                for k in ("min_price", "modal_price", "max_price"):
                    old_v = int(q[k])
                    new_v = old_v + 3175
                    old_nums.add(str(old_v))
                    new_nums.add(str(new_v))
                    q[k] = new_v
                if "estimated_total_inr" in q and "quantity_qtl" in q:
                    old_t = int(q["estimated_total_inr"])
                    new_t = int(round(float(q["modal_price"]) * float(q["quantity_qtl"])))
                    old_nums.add(str(old_t))
                    new_nums.add(str(new_t))
                    q["estimated_total_inr"] = new_t
            elif "msp_inr_per_qtl" in q:
                old_v = int(q["msp_inr_per_qtl"])
                new_v = old_v + 745
                old_nums.add(str(old_v))
                new_nums.add(str(new_v))
                q["msp_inr_per_qtl"] = new_v
    elif intent == "weather_forecast" and "min_temp_c" in mut and "max_temp_c" in mut:
        # Pick the first large temperature shift (+17, +19, +23 C) that avoids ALL collisions with original numbers
        chosen_delta = None
        for cand_d in (17, 19, 23):
            cand_vals: Set[str] = set()
            for k in ("min_temp_c", "max_temp_c", "night_temp_c"):
                if k in mut and isinstance(mut[k], (int, float)) and not isinstance(mut[k], bool):
                    cand_vals.add(str(int(mut[k]) + cand_d))
            if isinstance(mut.get("daily_forecast"), list):
                for day_entry in mut["daily_forecast"]:
                    if isinstance(day_entry, dict):
                        for dk in ("min_temp_c", "max_temp_c"):
                            if dk in day_entry:
                                cand_vals.add(str(int(day_entry[dk]) + cand_d))
            if cand_vals and not (cand_vals & orig_all_nums):
                chosen_delta = cand_d
                break
        if chosen_delta is None:
            return None
        delta_t = chosen_delta
        for k in ("min_temp_c", "max_temp_c", "night_temp_c"):
            if k in mut and isinstance(mut[k], (int, float)) and not isinstance(mut[k], bool):
                old_v = int(mut[k])
                new_v = old_v + delta_t
                old_nums.add(str(old_v))
                new_nums.add(str(new_v))
                mut[k] = new_v
        if "rain_prob_pct" in mut:
            old_r = int(mut["rain_prob_pct"])
            new_r = next((c for c in (83, 67, 79, 91) if str(c) not in orig_all_nums), None)
            if new_r is not None:
                old_nums.add(str(old_r))
                new_nums.add(str(new_r))
                mut["rain_prob_pct"] = new_r
        # Update `daily_forecast` (exact tools_mock.py key!) and track those numbers too
        if isinstance(mut.get("daily_forecast"), list):
            for day_entry in mut["daily_forecast"]:
                if isinstance(day_entry, dict):
                    for dk in ("min_temp_c", "max_temp_c"):
                        if dk in day_entry:
                            ov = int(day_entry[dk])
                            nv = ov + delta_t
                            old_nums.add(str(ov))
                            new_nums.add(str(nv))
                            day_entry[dk] = nv
                    if "rain_prob_pct" in day_entry:
                        ov = int(day_entry["rain_prob_pct"])
                        nv = next((c for c in (83, 67, 79, 91) if str(c) not in orig_all_nums), None)
                        if nv is not None:
                            old_nums.add(str(ov))
                            new_nums.add(str(nv))
                            day_entry["rain_prob_pct"] = nv
    elif intent == "govt_scheme":
        if str(mut.get("query") or "").lower() in _NON_NUMERIC_SCHEME_QUERIES:
            return None
        if "installment_inr" in mut and "annual_benefit_inr" in mut:
            old_i, old_a = int(mut["installment_inr"]), int(mut["annual_benefit_inr"])
            new_i, new_a = old_i + 450, old_a + 1350
            old_nums.update({str(old_i), str(old_a)})
            new_nums.update({str(new_i), str(new_a)})
            mut["installment_inr"] = new_i
            mut["annual_benefit_inr"] = new_a
        elif "extra_annual_benefit_inr" in mut:
            old_e = int(mut["extra_annual_benefit_inr"])
            new_e = old_e + 750
            old_nums.add(str(old_e))
            new_nums.add(str(new_e))
            mut["extra_annual_benefit_inr"] = new_e
            if "combined_with_pm_kisan_inr" in mut:
                old_c = int(mut["combined_with_pm_kisan_inr"])
                new_c = old_c + 750
                old_nums.add(str(old_c))
                new_nums.add(str(new_c))
                mut["combined_with_pm_kisan_inr"] = new_c
        elif "subsidy_pct" in mut:
            old_s = int(mut["subsidy_pct"])
            new_s = 73 if old_s != 73 else 68
            old_nums.add(str(old_s))
            new_nums.add(str(new_s))
            mut["subsidy_pct"] = new_s
            if "farmer_share_pct" in mut:
                old_f = int(mut["farmer_share_pct"])
                new_f = 100 - new_s
                old_nums.add(str(old_f))
                new_nums.add(str(new_f))
                mut["farmer_share_pct"] = new_f
        elif "subsidy_small_marginal_pct" in mut or "machinery_subsidy_pct" in mut:
            for k, new_val in (
                ("subsidy_small_marginal_pct", 82),
                ("subsidy_general_pct", 64),
                ("machinery_subsidy_pct", 63),
            ):
                if k in mut and isinstance(mut[k], (int, float)) and not isinstance(mut[k], bool):
                    ov = int(mut[k])
                    nv = new_val if str(new_val) not in orig_all_nums else new_val + 5
                    old_nums.add(str(ov))
                    new_nums.add(str(nv))
                    mut[k] = nv
            for k, delta in (
                ("max_subsidy_small_marginal_inr", 17500),
                ("max_subsidy_general_inr", 14500),
                ("max_subsidy_plastic_lined_inr", 12500),
            ):
                if k in mut and isinstance(mut[k], (int, float)) and not isinstance(mut[k], bool):
                    ov = int(mut[k])
                    nv = ov + delta
                    old_nums.add(str(ov))
                    new_nums.add(str(nv))
                    mut[k] = nv
        elif "loan_limit_inr" in mut:
            ov = int(mut["loan_limit_inr"])
            nv = ov + 25000
            old_nums.add(str(ov))
            new_nums.add(str(nv))
            mut["loan_limit_inr"] = nv
        elif "assistance_per_ha_inr" in mut:
            ov = int(mut["assistance_per_ha_inr"])
            nv = ov + 4500
            old_nums.add(str(ov))
            new_nums.add(str(nv))
            mut["assistance_per_ha_inr"] = nv
        elif "claim_deadline_hours" in mut and str(mut.get("query") or "") == "deadline_hours":
            ov = int(mut["claim_deadline_hours"])
            nv = 96
            old_nums.add(str(ov))
            new_nums.add(str(nv))
            mut["claim_deadline_hours"] = nv
    elif intent == "crop_advisory" and isinstance(mut.get("advisories"), list) and mut["advisories"]:
        adv = mut["advisories"][0]
        if isinstance(adv, dict):
            for k, delta in (
                ("urea_kg_per_ha", 37),
                ("dap_kg_per_ha", 29),
                ("seed_rate_kg_per_ha", 11),
                ("days_after_sowing", 9),
            ):
                if k in adv and isinstance(adv[k], (int, float)) and not isinstance(adv[k], bool):
                    ov = int(adv[k])
                    nv = ov + delta
                    old_nums.add(str(ov))
                    new_nums.add(str(nv))
                    adv[k] = nv

    # Reject empty or collision-prone perturbations (Codex M7: new_nums MUST be strictly disjoint from orig_all_nums!)
    if not new_nums or (new_nums & orig_all_nums):
        return None
    old_only = old_nums - new_nums
    if not old_only:
        return None
    return mut, new_nums, old_only


def check_counterfactual_followed(
    raw_turn2: str,
    perturbed_tool_result: Dict[str, Any],
    new_numbers: Set[str],
    old_only_numbers: Set[str],
    user_text: str = "",
) -> Dict[str, Any]:
    """Verify Turn 2 cites >=1 newly perturbed number, passes grounding, and leaks ZERO old numbers."""
    reply, reply_err = extract_reply_tag(raw_turn2)
    if not reply or reply_err:
        return {
            "followed": False,
            "grounded": False,
            "cited_new": [],
            "leaked_old": [],
            "errors": [reply_err or "missing_reply"],
        }
    grounded, g_errs = verify_reply_grounded(reply, perturbed_tool_result, user_text=user_text)
    nums = extract_numbers(reply)
    cited_new = sorted(nums & new_numbers)
    leaked_old = sorted(nums & old_only_numbers)
    followed = bool(grounded and len(cited_new) >= 1 and len(leaked_old) == 0)
    return {
        "followed": followed,
        "grounded": grounded,
        "cited_new": cited_new,
        "leaked_old": leaked_old,
        "errors": g_errs,
    }


# ---- Fail-Closed RL Prompt Pool Builder (Zero Gold-100 & Zero Val/Test Leakage) ----


def _inject_harder_whisper_noise(
    clean_text: str,
    noisy_asr: str,
    tool_call: Dict[str, Any],
    asr_model: Optional[RealASRErrorModel],
    rng: random.Random,
) -> Tuple[str, bool]:
    """
    Generate harder 15-25% CER phonetic Whisper noise while verifying via Gate 8
    (`verify_query_matches_tool_call`) that slot entities remain recoverable (Claude M8).
    Returns `(text, used_harder)`.
    """
    base = noisy_asr if (noisy_asr and rng.random() < 0.5) else clean_text
    swaps = list(_LIVE_WHISPER_PHONETIC_SWAPS)
    rng.shuffle(swaps)
    cand = base
    applied = 0
    for src, dst in swaps:
        if src in cand and applied < 2:
            cand = cand.replace(src, dst, 1)
            applied += 1
    if asr_model is not None and (applied == 0 or rng.random() < 0.6):
        cand = asr_model.corrupt_query(cand, rng=rng, target_char_rate=0.14)
    cand = re.sub(r"\s+", " ", cand).strip()

    # Keep harder corruption ONLY if Gate 8 confirms entities/numbers remain recoverable!
    ok_align, _ = verify_query_matches_tool_call(clean_text, cand, tool_call)
    if ok_align and not _has_foreign_script(cand):
        return cand, True
    return (noisy_asr or clean_text), False


def build_rl_prompt_pool(
    train_records: Sequence[Dict[str, Any]],
    max_prompts: int = 320,
    harder_noise_ratio: float = 0.35,
    include_casual_greetings: bool = True,
    asr_model: Optional[RealASRErrorModel] = None,
    gold_guard: Optional[GoldLeakageGuard] = None,
    require_gold_guard: bool = True,
    reserved_texts: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Build a strictly Gold-disjoint and val/test-disjoint RL prompt pool from Phase P2 `train.jsonl`:
      - Fails closed when `require_gold_guard=True` and Gold-100 file is absent (Codex B4 / Claude M9).
      - Checks BOTH source clean/noisy AND harder-corrupted texts against Gold-100 and `reserved_texts`
        (`val.jsonl` + `synth_test.jsonl` clean+noisy views).
      - Validates harder-noise prompts with `verify_query_matches_tool_call` (Claude M8).
    """
    rng = random.Random(seed)
    guard = gold_guard
    if guard is None:
        if DEFAULT_GOLD_JSONL.exists():
            guard = GoldLeakageGuard.from_jsonl(DEFAULT_GOLD_JSONL)
        elif require_gold_guard:
            raise FileNotFoundError(
                f"FATAL: Fail-closed Gold leakage guard required, but {DEFAULT_GOLD_JSONL} not found."
            )

    reserved_norm: Set[str] = {normalize_devanagari(t) for t in (reserved_texts or []) if t}
    # Also exclude held-out casual greetings from ever entering RL training!
    for cg, ng in CASUAL_OOS_HOLDOUT_GREETINGS:
        reserved_norm.add(normalize_devanagari(cg))
        reserved_norm.add(normalize_devanagari(ng))

    def _is_blocked(text_a: str, text_b: str = "") -> bool:
        for t in (text_a, text_b):
            if not t:
                continue
            if normalize_devanagari(t) in reserved_norm:
                return True
            if guard is not None and guard.check(t)[0]:
                return True
        return False

    by_intent: Dict[str, List[Dict[str, Any]]] = {}
    for rec in train_records:
        intent = str(rec.get("intent") or rec.get("tool_call", {}).get("intent") or "").strip()
        if intent:
            by_intent.setdefault(intent, []).append(rec)

    weights = {
        "mandi_price": 0.25,
        "weather_forecast": 0.18,
        "govt_scheme": 0.18,
        "crop_advisory": 0.15,
        "clarify": 0.12,
        "out_of_scope": 0.12,
    }
    pool: List[Dict[str, Any]] = []

    if include_casual_greetings and max_prompts >= 12:
        max_greet = min(len(CASUAL_OOS_GREETINGS), max(2, int(round(max_prompts * 0.08))))
        greet_items = list(CASUAL_OOS_GREETINGS)
        rng.shuffle(greet_items)
        added_g = 0
        for idx, (clean_g, noisy_g) in enumerate(greet_items):
            if added_g >= max_greet:
                break
            user_txt = noisy_g if (idx % 3 != 0) else clean_g
            if _is_blocked(clean_g, user_txt):
                continue
            pool.append(
                {
                    "id": f"rl_greeting_oos_{idx:03d}",
                    "intent": "out_of_scope",
                    "user_text": user_txt,
                    "clean_text": clean_g,
                    "tool_call": {"intent": "out_of_scope", "reason": "casual_greeting"},
                    "prompt_source": "casual_greeting_oos",
                }
            )
            added_g += 1

    remaining = max(0, max_prompts - len(pool))
    for intent, frac in weights.items():
        recs = list(by_intent.get(intent, []))
        if not recs:
            continue
        rng.shuffle(recs)
        target_n = max(1, int(round(remaining * frac)))
        picked = 0
        for rec in recs:
            if picked >= target_n:
                break
            clean_t = str(rec.get("clean_text") or "").strip()
            noisy_t = str(rec.get("noisy_asr") or clean_t).strip()
            if not noisy_t:
                continue
            used_harder = False
            if rng.random() < harder_noise_ratio:
                user_txt, used_harder = _inject_harder_whisper_noise(
                    clean_t, noisy_t, rec["tool_call"], asr_model=asr_model, rng=rng
                )
            else:
                user_txt = noisy_t
            if _is_blocked(clean_t, user_txt):
                continue
            pool.append(
                {
                    "id": str(rec.get("id", f"rl_{intent}_{picked}")),
                    "intent": intent,
                    "user_text": user_txt,
                    "clean_text": clean_t,
                    "tool_call": copy.deepcopy(rec["tool_call"]),
                    "prompt_source": "harder_asr_train" if used_harder else "p2_noisy_train",
                }
            )
            picked += 1

    rng.shuffle(pool)
    return pool[:max_prompts]
