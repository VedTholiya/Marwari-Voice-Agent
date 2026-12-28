"""
Gemma-3-4B-IT SFT Pipeline for Clean-SFT & Noisy-ASR-SFT Ablations (Zero Black Boxes).

Supports:
  - `--mode dryrun`    : 5-step Colab T4 / ROCm / CPU smoke test on 20 built-in Marwari farmer
                         examples covering all 6 locked intents (zero external files required).
  - `--mode lora_bf16` : Production MI300X Phase P3a training for Ablation #1 (`--input-field clean_text`)
                         and Ablation #2 (`--input-field noisy_asr`) with identical hyperparameters,
                         paired eligibility filtering, and cross-view (`clean_text` + `noisy_asr`)
                         validation evaluation (~17.8 GB / 192 GB VRAM on MI300X).

Verified invariants baked in:
  1. Always encodes `apply_chat_template` output with `add_special_tokens=False` (no double BOS).
  2. Resolves chat template policy up front (system-role support & `enable_thinking` flag).
     Note: two-step multi-turn masking is verified for Gemma-3-4B-IT; verify any new model
     family with its real tokenizer before production training.
  3. Mathematically asserts `full_ids[:len(prompt_ids)] == prompt_ids` and exact turn-end
     alignment before and after EVERY assistant turn (catches silent BPE boundary merges).
  4. Masks system, user query, `<tool_result>`, and padding strictly to `-100`, keeping all
     assistant turns INCLUDING `<end_of_turn>` supervised for training.
  5. Never adds custom special tokens for `<tool_call>` / `<reply>` (uses plain XML tags).
  6. Reports validation CE loss, full-turn BPB, AND canonical template-independent content-only
     BPB (`val_content_bpb`) on BOTH clean and noisy validation splits.

Usage examples:
  # 5-step dry run on 20 built-in farmer examples:
  python3 -m src.slm.sft_gemma --mode dryrun --max-steps 5

  # MI300X Phase P3a Clean-SFT vs Noisy-ASR-SFT:
  python3 -m src.slm.sft_gemma --mode lora_bf16 --train-jsonl data/train.jsonl \
      --val-jsonl data/val.jsonl --input-field noisy_asr --epochs 3 \
      --push-to-hub --hub-repo Ved-iitm/gemma-3-4b-marwari-noisy-sft
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.asr.eval_asr import normalize_devanagari
from src.evals.tools_mock import ACTION_INTENTS, NON_ACTION_INTENTS

DEFAULT_MODEL_ID = "google/gemma-3-4b-it"
DEFAULT_GOLD_JSONL = (
    Path(__file__).resolve().parents[2] / "marwari_gold_eval_kit" / "marwari_gold_100_prompts.jsonl"
)
_DISJOINT_GROUP_INTENTS = frozenset({"mandi_price", "weather_forecast"})
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

SYSTEM_PROMPT = (
    "तुम राजस्थान के किसानों के लिए एक मददगार मारवाड़ी/हिंदी वॉयस असिस्टेंट हो। "
    "यूज़र का इनपुट ASR से आया है जिसमें वर्तनी या उच्चारण की गलतियाँ हो सकती हैं। "
    "पहले सही टूल कॉल लिखो और फिर छोटा, साफ बोलचाल वाला जवाब दो (40 शब्दों से कम, कोई मार्कडाउन नहीं)।\n"
    "मान्य intents: mandi_price, weather_forecast, govt_scheme, crop_advisory, clarify, out_of_scope.\n"
    'आउटपुट फॉर्मेट:\n<tool_call>{"intent": "..."}</tool_call>\n<reply>...</reply>'
)

TWO_STEP_SYSTEM_PROMPT = (
    "तुम राजस्थान के किसानों के लिए मारवाड़ी/हिंदी वॉयस असिस्टेंट हो (इनपुट ASR से आया है जिसमें वर्तनी की गलती हो सकती है)।\n"
    "मान्य intents: mandi_price, weather_forecast, govt_scheme, crop_advisory, clarify, out_of_scope.\n"
    "1. mandi_price/weather_forecast/govt_scheme/crop_advisory: पहले केवल <tool_call>{JSON}</tool_call> लिखो; "
    "<tool_result>{JSON}</tool_result> मिलने के बाद केवल उसी के आंकड़ों से <reply>...</reply> में छोटा बोलचाल जवाब दो (<40 शब्द, नो मार्कडाउन)।\n"
    "2. clarify/out_of_scope: एक ही टर्न में <tool_call>{JSON}</tool_call> और <reply>...</reply> लिखो।"
)

# 20 realistic Marwari farmer dialogues spanning all 6 locked intents (for --mode dryrun).
# Deliberately distinct from the untouched 100-clip Gold Eval Set.
DUMMY_FARMER_EXAMPLES: List[Dict[str, str]] = [
    {
        "clean_text": "आज नागौर मंडी में जीरा रो भाव कांई है?",
        "noisy_asr": "आज ना गोर मंडी में जी रा रो भाओ काई है",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}</tool_call>\n'
            "<reply>आज नागौर मंडी में जीरा रो औसत भाव 24500 रुपया प्रति क्विंटल चाल रह्यो है।</reply>"
        ),
    },
    {
        "clean_text": "मेड़ता मंडी में ईसबगोल कतरो रुपया क्विंटल है आज?",
        "noisy_asr": "मेरता मंडी में इसब गोल कतरो रूपया क्विंटल है आज",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "isabgol", "mandi": "merta", "day": "today"}</tool_call>\n'
            "<reply>आज मेड़ता मंडी में ईसबगोल 14450 रुपया प्रति क्विंटल बिक रह्यो है।</reply>"
        ),
    },
    {
        "clean_text": "जोधपुर मंडी में बाजरी रो भाव बताओ सा।",
        "noisy_asr": "जोदपुर मंडी में बाज री रो भाओ बताओ सा",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "bajra", "mandi": "jodhpur", "day": "today"}</tool_call>\n'
            "<reply>जोधपुर मंडी में आज बाजरी रो भाव 2630 रुपया प्रति क्विंटल है।</reply>"
        ),
    },
    {
        "clean_text": "बीकानेर में ग्वार रो भाव आज तेज है के मंदा?",
        "noisy_asr": "बिकानेर में गवार रो भाओ आज तेज है के मंदा",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "guar", "mandi": "bikaner", "day": "today"}</tool_call>\n'
            "<reply>बीकानेर मंडी में ग्वार आज 5250 रुपया प्रति क्विंटल पे स्थिर चाल रह्यो है।</reply>"
        ),
    },
    {
        "clean_text": "पाली मंडी में सरसों रो ताजा रेट कांई चाल रह्यो है?",
        "noisy_asr": "पाली मंडी में सरसो रो ताजा रेट काई चल रियो है",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "sarson", "mandi": "pali", "day": "today"}</tool_call>\n'
            "<reply>आज पाली मंडी में सरसों रो भाव 5930 रुपया प्रति क्विंटल है।</reply>"
        ),
    },
    {
        "clean_text": "नोखा मंडी में मोठ रो भाव कतरो है?",
        "noisy_asr": "नोखा मंडी में मौत रो भाओ कतरो है",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "moth", "mandi": "nokha", "day": "today"}</tool_call>\n'
            "<reply>नोखा मंडी में आज मोठ 6350 रुपया प्रति क्विंटल बिक रह्यो है।</reply>"
        ),
    },
    {
        "clean_text": "काले सवेरे जोधपुर में बारिश आवसी कांई?",
        "noisy_asr": "काल सवेरे जोदपुर में बारीस आवसी काई",
        "assistant_target": (
            '<tool_call>{"intent": "weather_forecast", "district": "jodhpur", "day": "tomorrow", "event": "rain"}</tool_call>\n'
            "<reply>काले सवेरे जोधपुर में हल्का बादळ रहसी, बारिश री संभावना 20 परसेंट है।</reply>"
        ),
    },
    {
        "clean_text": "बाड़मेर में आज रात पाळो पड़ण रो डर है कांई?",
        "noisy_asr": "बाड़मेर में आज रात पालो पड़न रो डर है काई",
        "assistant_target": (
            '<tool_call>{"intent": "weather_forecast", "district": "barmer", "day": "tonight", "event": "frost"}</tool_call>\n'
            "<reply>आज रात बाड़मेर में तापमान 9 डिग्री रहण रो अनुमान है, पाळा रो खतरा कम है।</reply>"
        ),
    },
    {
        "clean_text": "नागौर में आज लू चालसी के मौसम ठीक रहसी?",
        "noisy_asr": "ना गोर में आज लु चालसी के मोसम ठीक रहसी",
        "assistant_target": (
            '<tool_call>{"intent": "weather_forecast", "district": "nagaur", "day": "today", "event": "heatwave"}</tool_call>\n'
            "<reply>आज नागौर में अधिकतम तापमान 23 डिग्री रहसी, लू रो कोई खतरा कोनी।</reply>"
        ),
    },
    {
        "clean_text": "सीकर में आवण वाळा तीन दिन ओळा पड़सी कांई?",
        "noisy_asr": "सीकर में आवन वाला तीन दिन ओला पड़सी काई",
        "assistant_target": (
            '<tool_call>{"intent": "weather_forecast", "district": "sikar", "days": 3, "event": "hail"}</tool_call>\n'
            "<reply>सीकर में अगले 3 दिन तापमान 3 से 21 डिग्री रहसी अर बारिश री संभावना 45 परसेंट है।</reply>"
        ),
    },
    {
        "clean_text": "पीएम-किसान री दो हजार री किस्त कियां चेक करूं?",
        "noisy_asr": "पी एम किसान री दो हजार री किश्त किया चेक करूं",
        "assistant_target": (
            '<tool_call>{"intent": "govt_scheme", "scheme": "pm_kisan", "query": "status_check"}</tool_call>\n'
            "<reply>पीएम-किसान पोर्टल पे अपना रजिस्ट्रेशन नंबर अर ओटीपी डाल के या नजदीकी ई-मित्र सूं किस्त चेक कर सको हो।</reply>"
        ),
    },
    {
        "clean_text": "फसल बीमा में नुकसान री सूचना कित्ता घंटा में देणी पड़ै?",
        "noisy_asr": "फसल बिमा में नुकसान री सुचना किता घंटा में देनी पड़े",
        "assistant_target": (
            '<tool_call>{"intent": "govt_scheme", "scheme": "pmfby", "query": "deadline_hours"}</tool_call>\n'
            "<reply>प्रधानमंत्री फसल बीमा योजना में फसल नुकसान री सूचना 72 घंटा के अंदर हेल्पलाइन 14447 पे देणी जरूरी है।</reply>"
        ),
    },
    {
        "clean_text": "राजस्थान तारबंदी योजना में खेत री बाड़ पे कितनी सब्सिडी मिलै?",
        "noisy_asr": "राजस्थान तार बंदी योजना में खेत री बाड़ पे कितनी सब्सिडी मिले",
        "assistant_target": (
            '<tool_call>{"intent": "govt_scheme", "scheme": "tarbandi", "query": "subsidy"}</tool_call>\n'
            "<reply>राजस्थान तारबंदी योजना में छोटे किसान ने 60 परसेंट तक या अधिकतम 48000 रुपया अनुदान मिलै है।</reply>"
        ),
    },
    {
        "clean_text": "कुसुम योजना में सोलर पंप खातिर आवेदन कठै करां?",
        "noisy_asr": "कुसुम योजना में सोलर पम्प खातिर आवेदन कठे करा",
        "assistant_target": (
            '<tool_call>{"intent": "govt_scheme", "scheme": "pm_kusum", "query": "apply"}</tool_call>\n'
            "<reply>पीएम-कुसुम सोलर पंप खातिर राज किसान साथी पोर्टल या नजदीकी ई-मित्र सूं जन आधार अर जमाबंदी के साथ आवेदन कर सको हो।</reply>"
        ),
    },
    {
        "clean_text": "जीरा में चरमा रोग लाग गयो है, कांई दवाई छिड़कूं?",
        "noisy_asr": "जी रा में चरमा रोग लाग गयो है काई दवाई छिड़कूं",
        "assistant_target": (
            '<tool_call>{"intent": "crop_advisory", "crop": "jeera", "issue": "blight"}</tool_call>\n'
            "<reply>जीरा में चरमा रोग खातिर मैन्कोजेब 2 ग्राम प्रति लीटर पानी में घोल के शाम ने छिड़काव करो अर ज्यादा सिंचाई रोको।</reply>"
        ),
    },
    {
        "clean_text": "सरसों में चेपा लाग गयो है, बचाव रो उपाय बताओ।",
        "noisy_asr": "सरसो में चे पा लाग गयो है बचाओ रो उपाय बताओ",
        "assistant_target": (
            '<tool_call>{"intent": "crop_advisory", "crop": "sarson", "issue": "aphids"}</tool_call>\n'
            "<reply>सरसों में चेपा रोकण खातिर इमिडाक्लोप्रिड 0.5 एमएल प्रति लीटर पानी में मिलाकर शाम के समय छिड़काव करजो।</reply>"
        ),
    },
    {
        "clean_text": "गेहूं में पहली सिंचाई कद करणी चाहिजे?",
        "noisy_asr": "गेहू में पेहली सिचाई कद करनी चाहिजे",
        "assistant_target": (
            '<tool_call>{"intent": "crop_advisory", "crop": "wheat", "issue": "first_irrigation"}</tool_call>\n'
            "<reply>गेहूं में पहली सिंचाई बुवाई के 21 दिन बाद सीआरआई अवस्था पे करणी सबसे बढ़िया रहै है।</reply>"
        ),
    },
    {
        "clean_text": "आज रो मंडी भाव बताओ सा।",
        "noisy_asr": "आज रो मंडी भाओ बताओ सा",
        "assistant_target": (
            '<tool_call>{"intent": "clarify", "missing": ["crop", "mandi"]}</tool_call>\n'
            "<reply>कृपया बताओ कि आप किस फसल अर किस मंडी रो आज रो भाव जाणणो चाहो हो?</reply>"
        ),
    },
    {
        "clean_text": "काल मेह आवसी कांई?",
        "noisy_asr": "काल में आवसी काई",
        "assistant_target": (
            '<tool_call>{"intent": "clarify", "missing": ["district"]}</tool_call>\n'
            "<reply>मौसम बतावण खातिर कृपया अपने जिला रो नाम बताओ सा।</reply>"
        ),
    },
    {
        "clean_text": "आज क्रिकेट मैच में कौन जीत्यो?",
        "noisy_asr": "आज क्रिकेट मेच में कोन जीत्यो",
        "assistant_target": (
            '<tool_call>{"intent": "out_of_scope", "reason": "non_agriculture"}</tool_call>\n'
            "<reply>माफ करजो सा, मैं केवल मंडी भाव, मौसम, खेती सलाह अर सरकारी किसान योजनाओं री जानकारी दे सकूं हूं।</reply>"
        ),
    },
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def native_bf16_supported() -> bool:
    """True only for hardware-native BF16 (ROCm MI300X or NVIDIA sm_80+), never emulated T4 BF16."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(getattr(torch.version, "hip", None)) or (
            torch.cuda.get_device_properties(0).major >= 8
        )


@dataclass(frozen=True)
class ChatTemplatePolicy:
    supports_enable_thinking: bool
    fold_system_into_user: bool
    non_final_assistant_differs: bool = False


def resolve_chat_template_policy(tokenizer: Any) -> ChatTemplatePolicy:
    """
    Resolve chat template capabilities once up front rather than retrying blindly per prefix.
    Also probes a 2-assistant-turn conversation to detect templates like Qwen3 (`enable_thinking=False`)
    where non-final assistant turns omit `<think>\\n\\n</think>\\n\\n` relative to `add_generation_prompt=True`.
    """
    probe_sys = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
    ]
    probe_folded = [
        {"role": "user", "content": "sys\n\nu1"},
        {"role": "assistant", "content": "a1"},
    ]
    base_pol: Optional[ChatTemplatePolicy] = None
    for fold in (False, True):
        msgs = probe_folded if fold else probe_sys
        for supports_thinking in (True, False):
            kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
            if supports_thinking:
                kwargs["enable_thinking"] = False
            try:
                out = tokenizer.apply_chat_template(msgs, **kwargs)
                if isinstance(out, str) and "sys" in out and "u1" in out and "a1" in out:
                    base_pol = ChatTemplatePolicy(
                        supports_enable_thinking=supports_thinking,
                        fold_system_into_user=fold,
                        non_final_assistant_differs=False,
                    )
                    break
            except TypeError:
                continue
            except Exception:
                break
        if base_pol is not None:
            break

    if base_pol is None:
        raise RuntimeError(
            "Tokenizer chat template failed preflight for both native system role and folded user turn."
        )

    # Probe 2-turn multi-turn prefix invariance (e.g. Gemma-3 vs Qwen3 non-final assistant rendering)
    probe_2turn = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]
    try:
        full_5 = render_chat(tokenizer, probe_2turn, add_generation_prompt=False, policy=base_pol)
        p_t1 = render_chat(tokenizer, probe_2turn[:2], add_generation_prompt=True, policy=base_pol)
        u_t1 = render_chat(tokenizer, probe_2turn[:3], add_generation_prompt=False, policy=base_pol)
        p_t2 = render_chat(tokenizer, probe_2turn[:4], add_generation_prompt=True, policy=base_pol)
        if full_5.startswith(p_t1) and full_5.startswith(u_t1) and full_5.startswith(p_t2):
            return base_pol
        if u_t1.startswith(p_t1) and full_5.startswith(p_t2):
            return ChatTemplatePolicy(
                supports_enable_thinking=base_pol.supports_enable_thinking,
                fold_system_into_user=base_pol.fold_system_into_user,
                non_final_assistant_differs=True,
            )
    except Exception:
        pass
    return base_pol


def render_chat(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    add_generation_prompt: bool,
    policy: Optional[ChatTemplatePolicy] = None,
) -> str:
    """Render chat messages deterministically using a single resolved ChatTemplatePolicy."""
    pol = policy or resolve_chat_template_policy(tokenizer)
    msgs_list = list(messages)
    if pol.fold_system_into_user and msgs_list and msgs_list[0].get("role") == "system" and len(msgs_list) >= 2:
        msgs_list = [
            {"role": "user", "content": f"{msgs_list[0]['content']}\n\n{msgs_list[1]['content']}"},
            *msgs_list[2:],
        ]
    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if pol.supports_enable_thinking:
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(msgs_list, **kwargs)


def _infer_record_intent(rec: Dict[str, Any]) -> Optional[str]:
    if rec.get("intent"):
        return str(rec["intent"]).strip()
    tc_obj = rec.get("tool_call")
    if isinstance(tc_obj, dict) and tc_obj.get("intent"):
        return str(tc_obj["intent"]).strip()
    tc_text = str(rec.get("tool_call_text") or "")
    m = _TOOL_CALL_RE.search(tc_text)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict) and parsed.get("intent"):
                return str(parsed["intent"]).strip()
        except json.JSONDecodeError:
            return None
    return None


def build_two_step_messages(
    rec: Dict[str, Any],
    input_field: str = "noisy_asr",
    system_prompt: str = TWO_STEP_SYSTEM_PROMPT,
) -> List[Dict[str, str]]:
    """
    Build a chat dialogue from a paired P2 record driven strictly by intent contract:
      - Action intents (`mandi_price`, `weather_forecast`, `govt_scheme`, `crop_advisory`):
        MUST have non-empty `tool_result_text` -> 5 messages (`system -> user -> assistant
        <tool_call> -> user <tool_result> -> assistant <reply>`).
      - Non-action intents (`clarify`, `out_of_scope`):
        MUST NOT have `tool_result_text` -> 3 messages (`system -> user -> assistant
        <tool_call>\\n<reply>`).
    """
    if input_field not in rec:
        raise KeyError(
            f"Record missing input_field={input_field!r}; available keys={list(rec.keys())}"
        )
    sys_msg = str(rec.get("system_prompt") or system_prompt)
    user_msg = str(rec[input_field])
    tool_call_text = str(rec["tool_call_text"]).strip()
    reply_text = str(rec["reply_text"]).strip()
    tool_result_raw = rec.get("tool_result_text")
    tool_result_str = str(tool_result_raw).strip() if tool_result_raw else ""

    intent = _infer_record_intent(rec)
    if intent in ACTION_INTENTS:
        if not tool_result_str:
            raise ValueError(
                f"Action intent {intent!r} (id={rec.get('id')!r}) requires non-empty 'tool_result_text'."
            )
        is_two_step = True
    elif intent in NON_ACTION_INTENTS:
        if tool_result_str:
            raise ValueError(
                f"Non-action intent {intent!r} (id={rec.get('id')!r}) must not include 'tool_result_text'."
            )
        is_two_step = False
    else:
        raise ValueError(
            f"Cannot determine valid locked intent for two-step record (id={rec.get('id')!r}, intent={intent!r})."
        )

    if is_two_step:
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": tool_call_text},
            {"role": "user", "content": tool_result_str},
            {"role": "assistant", "content": reply_text},
        ]
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": f"{tool_call_text}\n{reply_text}"},
    ]


def build_sft_example(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    max_seq_len: int = 1024,
    policy: Optional[ChatTemplatePolicy] = None,
) -> Optional[Dict[str, Any]]:
    """
    Tokenize a single-turn OR multi-turn chat dialogue and construct exact assistant-only
    `-100` labels across every assistant turn, plus canonical content-only labels for
    template-independent cross-family BPB (`val_content_bpb`).
    """
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("SFT messages must end with an 'assistant' turn")

    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not assistant_indices:
        raise ValueError("SFT messages must include at least one 'assistant' turn")

    pol = policy or resolve_chat_template_policy(tokenizer)
    full_str = render_chat(tokenizer, messages, add_generation_prompt=False, policy=pol)
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)

    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and full_ids.count(bos_id) > 1:
        raise ValueError(f"Double BOS token detected (bos_token_id={bos_id}, count={full_ids.count(bos_id)}).")

    # Reject truncated assistant targets rather than training on cut tool JSON or skewing BPB
    if len(full_ids) > max_seq_len:
        return None

    labels = [-100] * len(full_ids)
    content_labels = [-100] * len(full_ids)
    assistant_utf8_bytes = 0
    content_utf8_bytes = 0
    first_prompt_len = 0

    for turn_num, idx in enumerate(assistant_indices):
        prompt_str = render_chat(tokenizer, messages[:idx], add_generation_prompt=True, policy=pol)
        upto_str = render_chat(tokenizer, messages[: idx + 1], add_generation_prompt=False, policy=pol)

        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        upto_ids = tokenizer.encode(upto_str, add_special_tokens=False)

        if full_ids[: len(prompt_ids)] != prompt_ids or full_ids[: len(upto_ids)] != upto_ids:
            raise ValueError(
                f"Boundary merge detected between prompt and assistant tokens at turn index {idx}!"
            )
        if not upto_str.startswith(prompt_str):
            raise ValueError(
                f"Rendered template prefix mismatch at turn index {idx}: upto_str does not start with prompt_str."
            )
        if len(upto_ids) <= len(prompt_ids):
            return None

        if turn_num == 0:
            first_prompt_len = len(prompt_ids)

        labels[len(prompt_ids) : len(upto_ids)] = full_ids[len(prompt_ids) : len(upto_ids)]
        supervised_span = upto_str[len(prompt_str) :]
        assistant_utf8_bytes += len(supervised_span.encode("utf-8"))

        # Canonical content-only span (excludes trailing template markers like `<end_of_turn>\n`).
        # Fail closed instead of silently including template EOT tokens over content-only bytes (Codex M12).
        content_text = messages[idx]["content"]
        content_utf8_bytes += len(content_text.encode("utf-8"))
        content_prefix_str = prompt_str + content_text
        if not upto_str.startswith(content_prefix_str):
            raise ValueError(
                f"Content-only BPB alignment failed at turn index {idx}: "
                "rendered turn does not begin with prompt_str + assistant content."
            )
        content_end_ids = tokenizer.encode(content_prefix_str, add_special_tokens=False)
        if not (
            len(prompt_ids) < len(content_end_ids) <= len(upto_ids)
            and full_ids[: len(content_end_ids)] == content_end_ids
        ):
            raise ValueError(
                f"Content-only BPB token boundary merge detected at turn index {idx} "
                f"(prompt={len(prompt_ids)}, content_end={len(content_end_ids)}, upto={len(upto_ids)})."
            )
        content_labels[len(prompt_ids) : len(content_end_ids)] = full_ids[
            len(prompt_ids) : len(content_end_ids)
        ]

    supervised_tokens = sum(1 for lab in labels if lab != -100)
    if supervised_tokens == 0:
        return None

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "content_labels": content_labels,
        "prompt_len": first_prompt_len,
        "supervised_tokens": supervised_tokens,
        "assistant_utf8_bytes": assistant_utf8_bytes,
        "content_utf8_bytes": content_utf8_bytes,
        "assistant_turns": len(assistant_indices),
    }


def build_sft_examples_for_dialogue(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    max_seq_len: int = 1024,
    policy: Optional[ChatTemplatePolicy] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Build exact assistant-only SFT example(s) for a dialogue across model families:
      - When `policy.non_final_assistant_differs` is False (e.g. Gemma-3-4B-IT): packs all
        assistant turns into 1 sequence via `build_sft_example()` (identical to Round 1).
      - When `policy.non_final_assistant_differs` is True (e.g. Qwen3-4B with `enable_thinking=False`,
        where `<think>\\n\\n</think>\\n\\n` is emitted ONLY on the final assistant turn): emits one
        exact inference-matched example per assistant turn (`messages[:idx+1]` supervising ONLY turn `idx`)
        so Turn-1 training matches Turn-1 inference bit-for-bit with identical total supervised tokens
        and exact cross-family `val_content_bpb`.
    Returns None if ANY turn fails validation or exceeds `max_seq_len` (atomic dialogue eligibility).
    """
    pol = policy or resolve_chat_template_policy(tokenizer)
    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not assistant_indices:
        raise ValueError("SFT messages must include at least one 'assistant' turn")

    if (not pol.non_final_assistant_differs) or len(assistant_indices) == 1:
        ex = build_sft_example(tokenizer, messages, max_seq_len=max_seq_len, policy=pol)
        return [ex] if ex is not None else None

    turn_examples: List[Dict[str, Any]] = []
    bos_id = getattr(tokenizer, "bos_token_id", None)
    for idx in assistant_indices:
        sub_msgs = messages[: idx + 1]
        prompt_str = render_chat(tokenizer, sub_msgs[:-1], add_generation_prompt=True, policy=pol)
        upto_str = render_chat(tokenizer, sub_msgs, add_generation_prompt=False, policy=pol)
        if not upto_str.startswith(prompt_str):
            raise ValueError(
                f"Per-turn template prefix mismatch at turn index {idx}: upto_str does not start with prompt_str."
            )
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        upto_ids = tokenizer.encode(upto_str, add_special_tokens=False)
        if bos_id is not None and upto_ids.count(bos_id) > 1:
            raise ValueError(f"Double BOS token detected at turn index {idx}.")
        if len(upto_ids) > max_seq_len:
            return None
        if len(upto_ids) <= len(prompt_ids) or upto_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(f"Per-turn boundary merge detected at turn index {idx}.")

        content_text = messages[idx]["content"]
        content_prefix_str = prompt_str + content_text
        if not upto_str.startswith(content_prefix_str):
            raise ValueError(f"Per-turn content-only BPB alignment failed at turn index {idx}.")
        content_end_ids = tokenizer.encode(content_prefix_str, add_special_tokens=False)
        if not (
            len(prompt_ids) < len(content_end_ids) <= len(upto_ids)
            and upto_ids[: len(content_end_ids)] == content_end_ids
        ):
            raise ValueError(f"Per-turn content-only BPB token boundary merge at turn index {idx}.")

        labels = [-100] * len(upto_ids)
        content_labels = [-100] * len(upto_ids)
        labels[len(prompt_ids) : len(upto_ids)] = upto_ids[len(prompt_ids) : len(upto_ids)]
        content_labels[len(prompt_ids) : len(content_end_ids)] = upto_ids[len(prompt_ids) : len(content_end_ids)]
        supervised_tokens = len(upto_ids) - len(prompt_ids)
        turn_examples.append(
            {
                "input_ids": upto_ids,
                "attention_mask": [1] * len(upto_ids),
                "labels": labels,
                "content_labels": content_labels,
                "prompt_len": len(prompt_ids),
                "supervised_tokens": supervised_tokens,
                "assistant_utf8_bytes": len(upto_str[len(prompt_str) :].encode("utf-8")),
                "content_utf8_bytes": len(content_text.encode("utf-8")),
                "assistant_turns": 1,
            }
        )
    return turn_examples


def _record_to_messages(
    rec: Dict[str, Any],
    input_field: str,
    target_field: str,
    system_prompt: str,
) -> List[Dict[str, str]]:
    if "messages" in rec:
        return rec["messages"]
    if "tool_call_text" in rec and "reply_text" in rec:
        return build_two_step_messages(
            rec,
            input_field=input_field,
            system_prompt=TWO_STEP_SYSTEM_PROMPT,
        )
    if input_field not in rec:
        raise KeyError(
            f"Record missing input_field={input_field!r}; available keys={list(rec.keys())}"
        )
    if target_field not in rec:
        raise KeyError(
            f"Record missing target_field={target_field!r}; available keys={list(rec.keys())}"
        )
    return [
        {"role": "system", "content": rec.get("system_prompt", system_prompt)},
        {"role": "user", "content": rec[input_field]},
        {"role": "assistant", "content": rec[target_field]},
    ]


class FarmerSFTDataset(Dataset):
    """
    SFT dataset with optional strict paired eligibility filtering (`require_paired_fit=True`):
    when enabled on paired (`clean_text`, `noisy_asr`) records, a record is retained ONLY if
    BOTH clean and noisy renderings fit within `max_seq_len`, guaranteeing identical ordered
    examples and targets across Clean-SFT and Noisy-ASR-SFT ablations.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        input_field: str = "noisy_asr",
        target_field: str = "assistant_target",
        system_prompt: str = SYSTEM_PROMPT,
        max_seq_len: int = 1024,
        require_paired_fit: bool = False,
    ) -> None:
        self.examples: List[Dict[str, Any]] = []
        self.retained_ids: List[str] = []
        self.dropped_truncated = 0
        self.policy = resolve_chat_template_policy(tokenizer)
        target_hasher = hashlib.sha256()

        other_field = "clean_text" if input_field == "noisy_asr" else "noisy_asr"

        for idx, rec in enumerate(records):
            is_noisy_only = bool(rec.get("relabelled_clarify") is True or rec.get("arm_view_only") == "noisy_asr")
            if input_field == "clean_text" and is_noisy_only:
                raise ValueError(
                    f"Refusing input_field='clean_text' on noisy-only / relabelled_clarify record "
                    f"(id={rec.get('id')!r}). Relabelled clarify targets are valid ONLY for noisy_asr views."
                )

            msgs = _record_to_messages(rec, input_field, target_field, system_prompt)
            ex_list = build_sft_examples_for_dialogue(
                tokenizer, msgs, max_seq_len=max_seq_len, policy=self.policy
            )
            if ex_list is None:
                self.dropped_truncated += 1
                continue

            if require_paired_fit and (not is_noisy_only) and "messages" not in rec and other_field in rec:
                other_msgs = _record_to_messages(rec, other_field, target_field, system_prompt)
                other_ex_list = build_sft_examples_for_dialogue(
                    tokenizer, other_msgs, max_seq_len=max_seq_len, policy=self.policy
                )
                if other_ex_list is None:
                    self.dropped_truncated += 1
                    continue

            rec_id = str(rec.get("id") or f"row_{idx:05d}")
            self.retained_ids.append(rec_id)
            assistant_sig = "\x1f".join(m["content"] for m in msgs if m.get("role") == "assistant")
            target_hasher.update(f"{rec_id}\x1e{assistant_sig}\n".encode("utf-8"))
            self.examples.extend(ex_list)

        self.targets_sha256 = target_hasher.hexdigest()

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.examples[idx]


@dataclass
class CausalLMSFTCollator:
    """Right-pads causal LM batches with `pad_token_id`, `attention_mask=0`, and `labels=-100`."""

    pad_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels, batch_content_labels = [], [], [], []
        utf8_bytes = 0
        content_bytes = 0
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
            c_labs = f.get("content_labels", f["labels"])
            batch_content_labels.append(c_labs + [-100] * pad_n)
            utf8_bytes += int(f.get("assistant_utf8_bytes", 0))
            content_bytes += int(f.get("content_utf8_bytes", f.get("assistant_utf8_bytes", 0)))

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "content_labels": torch.tensor(batch_content_labels, dtype=torch.long),
            "assistant_utf8_bytes": utf8_bytes,
            "content_utf8_bytes": content_bytes,
        }


def compute_bpb(total_nll_nats: float, total_utf8_bytes: int) -> float:
    """
    Tokenizer-invariant Bits Per Byte (BPB) = total_NLL_nats / (ln(2) * total_utf8_bytes).
    Enables fair cross-family comparisons (Gemma-3 vs Qwen3 vs Llama-3.2).
    """
    if total_utf8_bytes <= 0:
        return float("nan")
    return total_nll_nats / (math.log(2.0) * total_utf8_bytes)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _autocast_ctx(device: str, autocast_dtype: Optional[torch.dtype]):
    if autocast_dtype is None or not device.startswith("cuda"):
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)


def _load_pretrained_with_dtype(model_cls: Any, model_id: str, dtype: torch.dtype, **kwargs: Any) -> Any:
    """Pass `dtype=` on transformers >= 4.56 / 5.x and `torch_dtype=` on older 4.x releases."""
    import transformers

    parts = transformers.__version__.split(".")
    try:
        major_minor = (int(parts[0]), int(parts[1]))
    except (IndexError, ValueError):
        major_minor = (5, 0)
    dtype_kw = "dtype" if major_minor >= (4, 56) else "torch_dtype"
    return model_cls.from_pretrained(model_id, **{dtype_kw: dtype, **kwargs})


def _microbatch_window_size(batch_idx: int, total_batches: int, grad_accum: int) -> int:
    window_start = ((batch_idx - 1) // grad_accum) * grad_accum
    return min(grad_accum, total_batches - window_start)


def build_gemma_lora_config(lora_r: int, lora_alpha: int, model: Any = None) -> Any:
    """
    Build LoRA config restricted to language-model projections.
    Excludes `vision_tower` when present (e.g. multimodal Gemma-3-4B-IT) and omits `exclude_modules`
    on text-only families (e.g. Qwen3-4B) to avoid unmatched-pattern warnings.
    """
    from peft import LoraConfig

    has_vision = True
    if model is not None and hasattr(model, "named_modules"):
        has_vision = any("vision_tower" in name for name, _ in model.named_modules())

    kwargs: Dict[str, Any] = {
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    if has_vision:
        kwargs["exclude_modules"] = ".*vision_tower.*"
    return LoraConfig(**kwargs)


def _validate_split_records(
    records: Sequence[Dict[str, Any]],
    expected_split: str,
    mode: str,
    gold_guard: Any = None,
    input_field: Optional[str] = None,
) -> None:
    seen_ids: Set[str] = set()
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Record #{i} in {expected_split} is not a JSON object.")

        rec_id = rec.get("id")
        if rec_id is not None:
            rec_id_str = str(rec_id)
            if rec_id_str in seen_ids:
                raise ValueError(f"Duplicate id={rec_id_str!r} inside {expected_split} split.")
            seen_ids.add(rec_id_str)

        if input_field == "clean_text" and (
            rec.get("relabelled_clarify") is True or rec.get("arm_view_only") == "noisy_asr"
        ):
            raise ValueError(
                f"Refusing input_field='clean_text' on noisy-only / relabelled_clarify record "
                f"in {expected_split} (id={rec_id!r})."
            )

        if rec.get("partition") == "official_test" or rec.get("allow_p2_noise") is False:
            raise ValueError(
                f"Refusing contaminated record in {expected_split} (id={rec_id!r}, "
                f"partition={rec.get('partition')!r}, allow_p2_noise={rec.get('allow_p2_noise')!r})."
            )

        rec_split = rec.get("split")
        if rec_split == "synth_test":
            raise ValueError(f"Refusing held-out synth_test record inside {expected_split} (id={rec_id!r}).")
        if mode == "lora_bf16":
            if rec_split is not None and rec_split != expected_split:
                raise ValueError(
                    f"Record split mismatch in {expected_split}: found split={rec_split!r} (id={rec_id!r})."
                )
            if "messages" in rec:
                raise ValueError(
                    f"Production mode `lora_bf16` forbids raw 'messages' records (id={rec_id!r}); "
                    "use paired clean_text/noisy_asr records so Clean-SFT vs Noisy-SFT ablations stay valid."
                )
            if "clean_text" not in rec or "noisy_asr" not in rec:
                raise ValueError(
                    f"Production mode `lora_bf16` requires paired 'clean_text' and 'noisy_asr' fields (id={rec_id!r})."
                )

        if gold_guard is not None:
            for fld in ("clean_text", "noisy_asr"):
                val = rec.get(fld)
                if val:
                    bad, reason = gold_guard.check(str(val))
                    if bad:
                        raise ValueError(
                            f"Gold-100 evaluation prompt leaked into {expected_split}.{fld} "
                            f"(id={rec_id!r}, reason={reason})!"
                        )


def _extract_atomic_mandi_pairs(records: Sequence[Dict[str, Any]]) -> Set[Tuple[str, str]]:
    from src.evals.tools_mock import BASE_CROP_PRICES, MANDI_OFFSETS

    pairs: Set[Tuple[str, str]] = set()
    for r in records:
        tc = r.get("tool_call")
        if not isinstance(tc, dict) or tc.get("intent") != "mandi_price":
            continue
        crops = [c.strip() for c in str(tc.get("crop", "")).split(",") if c.strip()]
        mandis = [m.strip() for m in str(tc.get("mandi", "")).split(",") if m.strip()]
        for c in crops:
            for m in mandis:
                if c in BASE_CROP_PRICES and m in MANDI_OFFSETS:
                    pairs.add((c, m))
    return pairs


def _extract_semantic_weather_keys(records: Sequence[Dict[str, Any]]) -> Set[Tuple[str, str]]:
    keys: Set[Tuple[str, str]] = set()
    for r in records:
        tc = r.get("tool_call")
        if not isinstance(tc, dict) or tc.get("intent") != "weather_forecast":
            continue
        dist = str(tc.get("district", "")).strip()
        ev = str(tc.get("event") or "general").strip()
        if dist:
            keys.add((dist, ev))
    return keys


def _assert_train_val_disjoint(
    train_recs: Sequence[Dict[str, Any]],
    val_recs: Sequence[Dict[str, Any]],
) -> None:
    """Enforce content-level cross-view, ID, group, and atomic mandi-pair disjointness."""
    train_ids = {str(r["id"]) for r in train_recs if r.get("id") is not None}
    val_ids = {str(r["id"]) for r in val_recs if r.get("id") is not None}
    if train_ids & val_ids:
        raise ValueError(f"Detected {len(train_ids & val_ids)} overlapping id(s) between train and val.")

    for field in ("clean_text", "noisy_asr"):
        tr_texts = {
            normalize_devanagari(str(r[field]))
            for r in train_recs
            if r.get(field) and normalize_devanagari(str(r[field]))
        }
        va_texts = {
            normalize_devanagari(str(r[field]))
            for r in val_recs
            if r.get(field) and normalize_devanagari(str(r[field]))
        }
        overlap = tr_texts & va_texts
        if overlap:
            raise ValueError(
                f"Detected {len(overlap)} overlapping normalized {field!r} example(s) between train and val."
            )

    # Codex M2: Cross-view disjointness (train clean/noisy union vs val clean/noisy union)
    tr_union = {
        normalize_devanagari(str(r[f]))
        for r in train_recs
        for f in ("clean_text", "noisy_asr")
        if r.get(f) and normalize_devanagari(str(r[f]))
    }
    va_union = {
        normalize_devanagari(str(r[f]))
        for r in val_recs
        for f in ("clean_text", "noisy_asr")
        if r.get(f) and normalize_devanagari(str(r[f]))
    }
    cross_overlap = tr_union & va_union
    if cross_overlap:
        raise ValueError(
            f"Detected {len(cross_overlap)} cross-view clean/noisy overlapping example(s) between train and val."
        )

    tr_groups = {
        str(r["scenario_group"])
        for r in train_recs
        if r.get("scenario_group") and r.get("intent") in _DISJOINT_GROUP_INTENTS
    }
    va_groups = {
        str(r["scenario_group"])
        for r in val_recs
        if r.get("scenario_group") and r.get("intent") in _DISJOINT_GROUP_INTENTS
    }
    group_overlap = tr_groups & va_groups
    if group_overlap:
        raise ValueError(
            f"Detected {len(group_overlap)} overlapping scenario_group(s) between train and val "
            f"(examples: {sorted(group_overlap)[:3]})."
        )

    # Codex B2: Atomic (crop, mandi) pair disjointness across single AND compound calls
    tr_pairs = _extract_atomic_mandi_pairs(train_recs)
    va_pairs = _extract_atomic_mandi_pairs(val_recs)
    pair_overlap = tr_pairs & va_pairs
    if pair_overlap:
        raise ValueError(
            f"Detected {len(pair_overlap)} overlapping atomic (crop, mandi) pair(s) between train and val "
            f"(examples: {sorted(pair_overlap)[:3]})."
        )

    # Codex B3: Semantic weather (district, event or 'general') disjointness across splits
    tr_w = _extract_semantic_weather_keys(train_recs)
    va_w = _extract_semantic_weather_keys(val_recs)
    w_overlap = tr_w & va_w
    if w_overlap:
        raise ValueError(
            f"Detected {len(w_overlap)} overlapping semantic weather (district, event) key(s) between train and val "
            f"(examples: {sorted(w_overlap)[:3]})."
        )


def _load_gold_guard(gold_jsonl: Optional[str], required: bool) -> Any:
    """Fail-closed Gold-100 exclusion in production mode (Codex M10)."""
    path = Path(gold_jsonl) if gold_jsonl else DEFAULT_GOLD_JSONL
    if not path.exists():
        if required:
            raise FileNotFoundError(
                f"Production SFT requires Gold-100 prompts for zero-leakage validation, not found: {path}"
            )
        return None
    from src.data.synth_farmer import GoldLeakageGuard

    return GoldLeakageGuard.from_jsonl(path)


def resolve_sft_records(
    mode: str,
    train_jsonl: Optional[str],
    val_jsonl: Optional[str],
    gold_jsonl: Optional[str] = None,
    input_field: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Load disjoint train/val records with strict content-level cross-view leakage, provenance,
    fail-closed Gold-100 exclusion, and production-mode guards.
    """
    if val_jsonl and not train_jsonl:
        raise ValueError("--val-jsonl cannot be provided without --train-jsonl.")
    if mode == "lora_bf16":
        if not train_jsonl:
            raise ValueError("--mode lora_bf16 requires --train-jsonl (built-in dummy examples are dryrun-only).")
        if not val_jsonl:
            raise ValueError("--mode lora_bf16 requires an explicit disjoint --val-jsonl.")

    require_gold = (mode == "lora_bf16") or bool(gold_jsonl)
    gold_guard = _load_gold_guard(gold_jsonl, required=require_gold) if require_gold else None

    if train_jsonl:
        train_path = Path(train_jsonl)
        all_train = load_jsonl(train_path)
        if val_jsonl:
            val_path = Path(val_jsonl)
            if train_path.resolve() == val_path.resolve():
                raise ValueError("--train-jsonl and --val-jsonl cannot point to the same file.")
            val_recs = load_jsonl(val_path)
            _assert_train_val_disjoint(all_train, val_recs)
            _validate_split_records(
                all_train, expected_split="train", mode=mode, gold_guard=gold_guard, input_field=input_field
            )
            _validate_split_records(
                val_recs, expected_split="val", mode=mode, gold_guard=gold_guard, input_field=input_field
            )
            return all_train, val_recs
        if len(all_train) < 2:
            raise ValueError("Need at least 2 records in --train-jsonl to split disjoint validation.")
        val_n = min(len(all_train) - 1, max(1, len(all_train) // 10))
        tr_split, va_split = all_train[:-val_n], all_train[-val_n:]
        _assert_train_val_disjoint(tr_split, va_split)
        _validate_split_records(
            tr_split, expected_split="train", mode=mode, gold_guard=gold_guard, input_field=input_field
        )
        _validate_split_records(
            va_split, expected_split="val", mode=mode, gold_guard=gold_guard, input_field=input_field
        )
        return tr_split, va_split

    # Built-in 20 farmer examples (16 train / 4 val) for fast zero-dependency dry runs
    return DUMMY_FARMER_EXAMPLES[:16], DUMMY_FARMER_EXAMPLES[16:]


def compute_training_schedule(
    num_batches: int,
    grad_accum: int,
    epochs: Optional[int],
    max_steps: Optional[int],
    mode: str,
    warmup_ratio: float = 0.05,
) -> Tuple[int, int, int]:
    """Compute `(epochs, total_opt_steps, warmup_steps)` accurately capping by epochs when set."""
    if num_batches <= 0:
        raise ValueError(f"num_batches must be positive, got {num_batches}")
    if grad_accum <= 0:
        raise ValueError(f"grad_accum must be positive, got {grad_accum}")
    if epochs is not None and epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {epochs}")
    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"--max-steps must be positive, got {max_steps}")

    steps_per_epoch = max(1, math.ceil(num_batches / grad_accum))
    if epochs is None:
        if max_steps is not None:
            epochs = max(1, math.ceil(max_steps / steps_per_epoch))
        else:
            epochs = 1 if mode == "dryrun" else 3
    epoch_capacity = steps_per_epoch * epochs
    total_opt_steps = min(max_steps, epoch_capacity) if max_steps is not None else epoch_capacity
    warmup_steps = int(total_opt_steps * warmup_ratio) if total_opt_steps >= 10 else 0
    return epochs, total_opt_steps, warmup_steps


@torch.no_grad()
def evaluate_sft(
    model: Any,
    val_loader: DataLoader,
    device: str,
    autocast_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """
    Compute exact token-weighted validation CE loss, full-turn BPB (including EOT), and
    canonical content-only BPB (`val_content_bpb`, template-independent across model families).
    """
    was_training = model.training
    model.eval()

    total_nll_nats = 0.0
    total_supervised_tokens = 0
    total_utf8_bytes = 0

    total_content_nll_nats = 0.0
    total_content_tokens = 0
    total_content_bytes = 0

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        n_tokens = int((labels[:, 1:] != -100).sum().item())
        if n_tokens == 0:
            continue

        with _autocast_ctx(device, autocast_dtype):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        if not torch.isfinite(out.loss):
            raise RuntimeError(f"Non-finite validation loss encountered: {out.loss}")

        total_nll_nats += float(out.loss.item()) * n_tokens
        total_supervised_tokens += n_tokens
        total_utf8_bytes += int(batch["assistant_utf8_bytes"])

        logits = getattr(out, "logits", None)
        if logits is not None and "content_labels" in batch:
            c_labels = batch["content_labels"].to(device)
            shift_c_labels = c_labels[:, 1:].contiguous()
            n_c_tokens = int((shift_c_labels != -100).sum().item())
            if n_c_tokens > 0:
                shift_logits = logits[:, :-1, :].float().contiguous()
                c_nll = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_c_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_content_nll_nats += float(c_nll.item())
                total_content_tokens += n_c_tokens
                total_content_bytes += int(batch.get("content_utf8_bytes", batch["assistant_utf8_bytes"]))

    if was_training:
        model.train()

    if total_supervised_tokens == 0 or total_utf8_bytes == 0:
        raise ValueError(
            "Validation split produced zero supervised tokens or bytes "
            f"(tokens={total_supervised_tokens}, bytes={total_utf8_bytes})."
        )

    mean_ce = total_nll_nats / total_supervised_tokens
    bpb = compute_bpb(total_nll_nats, total_utf8_bytes)
    if not (math.isfinite(mean_ce) and math.isfinite(bpb)):
        raise RuntimeError(f"Non-finite validation metrics: ce={mean_ce}, bpb={bpb}")

    metrics: Dict[str, float] = {
        "val_ce_loss": round(mean_ce, 5),
        "val_bpb": round(bpb, 5),
        "val_supervised_tokens": total_supervised_tokens,
    }
    if total_content_tokens > 0 and total_content_bytes > 0:
        c_ce = total_content_nll_nats / total_content_tokens
        c_bpb = compute_bpb(total_content_nll_nats, total_content_bytes)
        metrics["val_content_ce_loss"] = round(c_ce, 5)
        metrics["val_content_bpb"] = round(c_bpb, 5)
    return metrics


def train_sft(args: argparse.Namespace) -> Dict[str, Any]:
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if args.grad_accum <= 0:
        raise ValueError(f"--grad-accum must be positive, got {args.grad_accum}")
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError(f"--max-steps must be positive, got {args.max_steps}")

    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best_adapter"

    if args.push_to_hub:
        from src.asr.train_whisper import verify_hub_write_access

        verify_hub_write_access(args.hub_repo, private=not args.public_hub)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    bf16_ok = use_cuda and native_bf16_supported()

    if args.dtype == "fp32":
        base_dtype = torch.float32
        autocast_dtype = None
    elif args.dtype == "bf16":
        if use_cuda and not bf16_ok:
            raise RuntimeError("--dtype bf16 requested on a GPU without native BF16 support.")
        base_dtype = torch.bfloat16
        autocast_dtype = torch.bfloat16 if use_cuda else None
    elif args.dtype == "fp16":
        base_dtype = torch.float16
        autocast_dtype = torch.float16 if use_cuda else None
    else:  # auto
        if bf16_ok:
            base_dtype = torch.bfloat16
            autocast_dtype = torch.bfloat16
        elif use_cuda:
            base_dtype = torch.float16
            autocast_dtype = torch.float16
        else:
            base_dtype = torch.float32
            autocast_dtype = None

    use_grad_scaler = autocast_dtype == torch.float16
    if autocast_dtype == torch.float16 and "gemma-3" in args.model_id.lower():
        print(
            "[WARNING] Gemma-3 activations can overflow FP16 (max 65,504) on T4 GPUs and produce NaN loss. "
            "For T4 dry runs, prefer `--model-id google/gemma-3-1b-it --dtype fp32` (same 262k tokenizer & template); "
            "on MI300X/A100 use native BF16 (`--dtype bf16`)."
        )

    model_revision = getattr(args, "model_revision", None)
    if model_revision is not None:
        model_revision = str(model_revision).strip() or None
    rev_kwargs: Dict[str, Any] = {}
    if model_revision and not Path(args.model_id).exists():
        rev_kwargs["revision"] = model_revision

    print(
        f"[env] mode={args.mode} | model={args.model_id}@{model_revision or 'HEAD'} | device={device} | "
        f"input_field={args.input_field} | max_seq_len={args.max_seq_len} | "
        f"base_dtype={base_dtype} | autocast={autocast_dtype}"
    )

    train_recs, val_recs = resolve_sft_records(
        mode=args.mode,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        gold_jsonl=getattr(args, "gold_jsonl", None),
        input_field=args.input_field,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, **rev_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    paired_data = all("clean_text" in r and "noisy_asr" in r for r in train_recs) and all(
        "clean_text" in r and "noisy_asr" in r for r in val_recs
    )
    require_paired_fit = paired_data

    train_ds = FarmerSFTDataset(
        train_recs,
        tokenizer=tokenizer,
        input_field=args.input_field,
        max_seq_len=args.max_seq_len,
        require_paired_fit=require_paired_fit,
    )
    val_ds = FarmerSFTDataset(
        val_recs,
        tokenizer=tokenizer,
        input_field=args.input_field,
        max_seq_len=args.max_seq_len,
        require_paired_fit=require_paired_fit,
    )

    other_field = "clean_text" if args.input_field == "noisy_asr" else "noisy_asr"
    val_cross_ds: Optional[FarmerSFTDataset] = None
    if paired_data:
        val_cross_ds = FarmerSFTDataset(
            val_recs,
            tokenizer=tokenizer,
            input_field=other_field,
            max_seq_len=args.max_seq_len,
            require_paired_fit=True,
        )
        if val_cross_ds.retained_ids != val_ds.retained_ids:
            raise RuntimeError("Paired eligibility invariant violated between clean and noisy val splits!")

    if getattr(args, "fail_on_drop", False) and (train_ds.dropped_truncated > 0 or val_ds.dropped_truncated > 0):
        raise RuntimeError(
            f"--fail-on-drop set but examples exceeded max_seq_len={args.max_seq_len}: "
            f"train_dropped={train_ds.dropped_truncated}, val_dropped={val_ds.dropped_truncated}"
        )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Retained SFT splits must be non-empty (got train={len(train_ds)}, val={len(val_ds)}, "
            f"dropped_truncated=({train_ds.dropped_truncated}, {val_ds.dropped_truncated}))"
        )
    print(
        f"[data] Ready (paired_fit={require_paired_fit}): train={len(train_ds)}, val={len(val_ds)} "
        f"(dropped >{args.max_seq_len} tokens: train={train_ds.dropped_truncated}, val={val_ds.dropped_truncated})"
    )

    collator = CausalLMSFTCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    val_cross_loader = (
        DataLoader(val_cross_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
        if val_cross_ds is not None
        else None
    )

    model = _load_pretrained_with_dtype(
        AutoModelForCausalLM,
        args.model_id,
        base_dtype,
        attn_implementation="sdpa",
        **rev_kwargs,
    )
    model.config.use_cache = False

    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_r = args.lora_r if args.lora_r is not None else (16 if args.mode == "dryrun" else 32)
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else lora_r * 2
    lora_cfg = build_gemma_lora_config(lora_r=lora_r, lora_alpha=lora_alpha, model=model)
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    model.print_trainable_parameters()
    model.to(device)

    epochs, total_opt_steps, warmup_steps = compute_training_schedule(
        num_batches=len(train_loader),
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        max_steps=args.max_steps,
        mode=args.mode,
        warmup_ratio=args.warmup_ratio,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_opt_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    def _eval_both_views() -> Tuple[Dict[str, float], Optional[Dict[str, float]], Optional[Dict[str, float]]]:
        primary = evaluate_sft(model, val_loader, device=device, autocast_dtype=autocast_dtype)
        cross = (
            evaluate_sft(model, val_cross_loader, device=device, autocast_dtype=autocast_dtype)
            if val_cross_loader is not None
            else None
        )
        if args.input_field == "clean_text":
            return primary, primary, cross
        return primary, cross, primary

    history: List[Dict[str, Any]] = []
    base_val, base_clean, base_noisy = _eval_both_views()
    cross_msg = ""
    if base_clean and base_noisy:
        cross_msg = (
            f" | clean_ce={base_clean['val_ce_loss']:.4f} (bpb={base_clean['val_bpb']:.4f})"
            f" | noisy_ce={base_noisy['val_ce_loss']:.4f} (bpb={base_noisy['val_bpb']:.4f})"
        )
    print(f"[eval epoch=0] primary({args.input_field})_ce={base_val['val_ce_loss']:.4f}{cross_msg}")
    history.append(
        {"epoch": 0, "train_loss": None, "val": base_val, "val_clean": base_clean, "val_noisy": base_noisy}
    )

    baseline_val_ce = base_val["val_ce_loss"]
    best_val_ce = float("inf")
    best_select_ce = float("inf")
    best_val_clean: Optional[Dict[str, float]] = None
    best_val_noisy: Optional[Dict[str, float]] = None
    best_epoch = 0
    selected_checkpoint_epoch = 0
    selected_checkpoint_opt_step = 0
    checkpoint_select = getattr(args, "checkpoint_select", "best_own")
    saved_this_run = False
    global_opt_step = 0
    consecutive_skips = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_steps = 0
        total_batches = len(train_loader)

        for batch_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            window_size = _microbatch_window_size(batch_idx, total_batches, args.grad_accum)
            with _autocast_ctx(device, autocast_dtype):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                raw_loss = out.loss
                if not torch.isfinite(raw_loss):
                    raise RuntimeError(f"Non-finite SFT training loss at epoch={epoch}, batch={batch_idx}: {raw_loss}")
                loss = raw_loss / window_size

            if use_grad_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(raw_loss.item())
            micro_steps += 1

            is_update = (batch_idx % args.grad_accum == 0) or (batch_idx == total_batches)
            if is_update:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                if not use_grad_scaler and not torch.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Non-finite gradient norm in unscaled BF16/FP32 at epoch={epoch}, batch={batch_idx}: {grad_norm}"
                    )
                if use_grad_scaler:
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    step_ran = scaler.get_scale() >= scale_before
                else:
                    optimizer.step()
                    step_ran = True
                optimizer.zero_grad(set_to_none=True)
                if step_ran:
                    scheduler.step()
                    global_opt_step += 1
                    consecutive_skips = 0
                else:
                    consecutive_skips += 1
                    if consecutive_skips >= 10:
                        raise RuntimeError("Aborting: 10 consecutive FP16 GradScaler overflow steps.")

                if step_ran and (global_opt_step == 1 or global_opt_step % args.log_every == 0):
                    mem_str = (
                        f" | VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB "
                        f"(peak={torch.cuda.max_memory_allocated() / 1e9:.2f} GB)"
                        if use_cuda
                        else ""
                    )
                    print(
                        f"  step {global_opt_step}/{total_opt_steps} | "
                        f"loss={running_loss / micro_steps:.4f} | lr={scheduler.get_last_lr()[0]:.2e}{mem_str}"
                    )

                if args.max_steps is not None and global_opt_step >= args.max_steps:
                    break

        avg_train_loss = running_loss / max(1, micro_steps)
        val_metrics, val_clean_m, val_noisy_m = _eval_both_views()
        c_str = ""
        if val_clean_m and val_noisy_m:
            c_str = (
                f" | clean_ce={val_clean_m['val_ce_loss']:.4f} (bpb={val_clean_m['val_bpb']:.4f})"
                f" | noisy_ce={val_noisy_m['val_ce_loss']:.4f} (bpb={val_noisy_m['val_bpb']:.4f})"
            )
        print(
            f"[eval epoch={epoch}] train_loss={avg_train_loss:.4f} | "
            f"val_ce={val_metrics['val_ce_loss']:.4f} | val_bpb={val_metrics['val_bpb']:.4f}{c_str}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "val": val_metrics,
                "val_clean": val_clean_m,
                "val_noisy": val_noisy_m,
            }
        )

        select_metric = (
            val_noisy_m["val_ce_loss"]
            if (checkpoint_select == "best_noisy" and val_noisy_m is not None)
            else val_metrics["val_ce_loss"]
        )
        should_save = False
        if global_opt_step > 0:
            if checkpoint_select == "final":
                should_save = True
            elif (not saved_this_run) or (select_metric <= best_select_ce):
                should_save = True

        if global_opt_step > 0 and val_metrics["val_ce_loss"] <= best_val_ce:
            best_val_ce = val_metrics["val_ce_loss"]
            best_epoch = epoch

        if should_save:
            best_select_ce = select_metric
            best_val_clean = val_clean_m
            best_val_noisy = val_noisy_m
            selected_checkpoint_epoch = epoch
            selected_checkpoint_opt_step = global_opt_step
            from src.asr.train_whisper import _atomic_save_dir

            def _write_adapter(staging_dir: Path) -> None:
                model.save_pretrained(staging_dir)
                tokenizer.save_pretrained(staging_dir)

            _atomic_save_dir(best_dir, _write_adapter)
            saved_this_run = True
            print(
                f"  ✓ Saved adapter ({checkpoint_select}) -> {best_dir} "
                f"(epoch={epoch}, opt_step={global_opt_step}, val_ce={val_metrics['val_ce_loss']:.4f})"
            )

        if args.max_steps is not None and global_opt_step >= args.max_steps:
            break

    if global_opt_step == 0 or not saved_this_run:
        raise RuntimeError(
            f"SFT completed without valid parameter updates or saved adapter "
            f"(global_opt_steps={global_opt_step}, saved_this_run={saved_this_run})."
        )
    if args.max_steps is not None and global_opt_step < total_opt_steps:
        raise RuntimeError(
            f"Requested {total_opt_steps} optimizer steps (--max-steps={args.max_steps}) "
            f"but completed only {global_opt_step}."
        )

    payload: Dict[str, Any] = {
        "model_id": args.model_id,
        "model_revision": model_revision,
        "mode": args.mode,
        "seed": args.seed,
        "dataset_revision": getattr(args, "dataset_revision", None),
        "actual_base_dtype": str(base_dtype),
        "actual_autocast_dtype": str(autocast_dtype) if autocast_dtype else "fp32",
        "input_field": args.input_field,
        "max_seq_len": args.max_seq_len,
        "epochs": epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "max_grad_norm": args.max_grad_norm,
        "paired_eligibility_filter": require_paired_fit,
        "non_final_assistant_per_turn_split": bool(train_ds.policy.non_final_assistant_differs),
        "retained_train_dialogues": len(train_ds.retained_ids),
        "retained_val_dialogues": len(val_ds.retained_ids),
        "retained_train_count": len(train_ds),
        "retained_val_count": len(val_ds),
        "dropped_train_count": train_ds.dropped_truncated,
        "dropped_val_count": val_ds.dropped_truncated,
        "retained_train_ids": train_ds.retained_ids,
        "retained_val_ids": val_ds.retained_ids,
        "train_targets_sha256": train_ds.targets_sha256,
        "val_targets_sha256": val_ds.targets_sha256,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "checkpoint_select": checkpoint_select,
        "selected_checkpoint_epoch": selected_checkpoint_epoch,
        "selected_checkpoint_opt_step": selected_checkpoint_opt_step,
        "global_opt_steps": global_opt_step,
        "baseline_val_ce": round(baseline_val_ce, 5),
        "best_val_ce": round(best_val_ce, 5),
        "best_val_clean": best_val_clean,
        "best_val_noisy": best_val_noisy,
        "best_epoch": best_epoch,
        "improved_over_baseline": bool(best_val_ce < baseline_val_ce),
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "history": history,
    }
    metrics_path = out_dir / "sft_metrics.json"
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    if args.push_to_hub:
        from src.asr.train_whisper import push_artifacts_to_hub

        push_artifacts_to_hub(
            best_checkpoint_dir=best_dir,
            artifact_files=[metrics_path],
            hub_repo=args.hub_repo,
            private=not args.public_hub,
        )

    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assistant-only -100 masked LoRA SFT for Gemma-3-4B-IT (Clean-SFT & Noisy-ASR-SFT)."
    )
    parser.add_argument("--mode", choices=["dryrun", "lora_bf16"], default="dryrun")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=None, help="Pinned 40-char HF base model commit SHA.")
    parser.add_argument("--train-jsonl", default=None)
    parser.add_argument("--val-jsonl", default=None)
    parser.add_argument("--gold-jsonl", default=None)
    parser.add_argument("--dataset-revision", default=None, help="Pinned HF dataset commit SHA for provenance.")
    parser.add_argument("--input-field", default="noisy_asr", choices=["clean_text", "noisy_asr"])
    parser.add_argument(
        "--checkpoint-select",
        default="best_own",
        choices=["best_own", "best_noisy", "final"],
        help="Checkpoint selection policy (`final` enforces matched optimizer steps across Clean-SFT & Noisy-SFT).",
    )
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--fail-on-drop", action="store_true", help="Abort if any example exceeds max_seq_len.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/gemma_sft")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-repo", default="Ved-iitm/gemma-3-4b-marwari-sft")
    parser.add_argument("--public-hub", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train_sft(parse_args())
