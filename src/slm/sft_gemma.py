"""
Gemma-3-4B-IT SFT Pipeline for Clean-SFT & Noisy-ASR-SFT Ablations (Zero Black Boxes).

Supports:
  - `--mode dryrun`    : 5-step Colab T4 / ROCm / CPU smoke test on 20 built-in Marwari farmer
                         examples covering all 6 locked intents (zero external files required).
  - `--mode lora_bf16` : Production MI300X Phase P3a training for Ablation #1 (`--input-field clean_text`)
                         and Ablation #2 (`--input-field noisy_asr`) with identical hyperparameters
                         (~17.8 GB / 192 GB VRAM on MI300X).

Verified Module 1 invariants baked in:
  1. Always encodes `apply_chat_template` output with `add_special_tokens=False` (no double BOS).
  2. Passes `enable_thinking=False` when supported (safe for future `Qwen3-4B` baselines).
  3. Mathematically asserts `full_ids[:len(prompt_ids)] == prompt_ids` (catches silent BPE merges).
  4. Masks prompt + padding to `-100`, keeping all assistant tokens INCLUDING `<end_of_turn>` unmasked.
  5. Never adds custom special tokens for `<tool_call>` / `<reply>` (uses plain XML tags).
  6. Reports validation loss AND Bits Per Byte (BPB) — tokenizer-invariant for cross-family papers.

Usage examples:
  # Colab T4 / P0 5-step dry run on 20 built-in farmer examples:
  python3 -m src.slm.sft_gemma --mode dryrun --max-steps 5

  # MI300X Phase P3a Clean-SFT vs Noisy-ASR-SFT:
  python3 -m src.slm.sft_gemma --mode lora_bf16 --train-jsonl data/farmer_train.jsonl \
      --val-jsonl data/farmer_val.jsonl --input-field noisy_asr --epochs 3 \
      --push-to-hub --hub-repo Ved-iitm/gemma-3-4b-marwari-noisy-sft
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

DEFAULT_MODEL_ID = "google/gemma-3-4b-it"

SYSTEM_PROMPT = (
    "तुम राजस्थान के किसानों के लिए एक मददगार मारवाड़ी/हिंदी वॉयस असिस्टेंट हो। "
    "यूज़र का इनपुट ASR से आया है जिसमें वर्तनी या उच्चारण की गलतियाँ हो सकती हैं। "
    "पहले सही टूल कॉल लिखो और फिर छोटा, साफ बोलचाल वाला जवाब दो (40 शब्दों से कम, कोई मार्कडाउन नहीं)।\n"
    "मान्य intents: mandi_price, weather_forecast, govt_scheme, crop_advisory, clarify, out_of_scope.\n"
    'आउटपुट फॉर्मेट:\n<tool_call>{"intent": "..."}</tool_call>\n<reply>...</reply>'
)

# 20 realistic Marwari farmer dialogues spanning all 6 locked intents (for --mode dryrun).
# Deliberately distinct from the untouched 100-clip Gold Eval Set.
DUMMY_FARMER_EXAMPLES: List[Dict[str, str]] = [
    {
        "clean_text": "आज नागौर मंडी में जीरा रो भाव कांई है?",
        "noisy_asr": "आज ना गोर मंडी में जी रा रो भाओ काई है",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"}</tool_call>\n'
            "<reply>आज नागौर मंडी में जीरा रो औसत भाव बाईस हजार पांच सौ रुपया प्रति क्विंटल चाल रह्यो है।</reply>"
        ),
    },
    {
        "clean_text": "मेड़ता मंडी में ईसबगोल कतरो रुपया क्विंटल है आज?",
        "noisy_asr": "मेरता मंडी में इसब गोल कतरो रूपया क्विंटल है आज",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "isabgol", "mandi": "merta", "day": "today"}</tool_call>\n'
            "<reply>आज मेड़ता मंडी में ईसबगोल चौदह हजार दो सौ रुपया प्रति क्विंटल बिक रह्यो है।</reply>"
        ),
    },
    {
        "clean_text": "जोधपुर मंडी में बाजरी रो भाव बताओ सा।",
        "noisy_asr": "जोदपुर मंडी में बाज री रो भाओ बताओ सा",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "bajra", "mandi": "jodhpur", "day": "today"}</tool_call>\n'
            "<reply>जोधपुर मंडी में आज बाजरी रो भाव दो हजार तीन सौ पचास रुपया प्रति क्विंटल है।</reply>"
        ),
    },
    {
        "clean_text": "बीकानेर में ग्वार रो भाव आज तेज है के मंदा?",
        "noisy_asr": "बिकानेर में गवार रो भाओ आज तेज है के मंदा",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "guar", "mandi": "bikaner", "day": "today"}</tool_call>\n'
            "<reply>बीकानेर मंडी में ग्वार आज पांच हजार तीन सौ रुपया प्रति क्विंटल पे स्थिर चाल रह्यो है।</reply>"
        ),
    },
    {
        "clean_text": "पाली मंडी में सरसों रो ताजा रेट कांई चाल रह्यो है?",
        "noisy_asr": "पाली मंडी में सरसो रो ताजा रेट काई चल रियो है",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "sarson", "mandi": "pali", "day": "today"}</tool_call>\n'
            "<reply>आज पाली मंडी में सरसों रो भाव पांच हजार आठ सौ रुपया प्रति क्विंटल है।</reply>"
        ),
    },
    {
        "clean_text": "नोखा मंडी में मोठ रो भाव कतरो है?",
        "noisy_asr": "नोखा मंडी में मौत रो भाओ कतरो है",
        "assistant_target": (
            '<tool_call>{"intent": "mandi_price", "crop": "moth", "mandi": "nokha", "day": "today"}</tool_call>\n'
            "<reply>नोखा मंडी में आज मोठ छह हजार चार सौ रुपया प्रति क्विंटल बिक रह्यो है।</reply>"
        ),
    },
    {
        "clean_text": "काले सवेरे जोधपुर में बारिश आवसी कांई?",
        "noisy_asr": "काल सवेरे जोदपुर में बारीस आवसी काई",
        "assistant_target": (
            '<tool_call>{"intent": "weather_forecast", "district": "jodhpur", "day": "tomorrow", "event": "rain"}</tool_call>\n'
            "<reply>काले सवेरे जोधपुर में हल्का बादळ रहसी, बारिश री संभावना कम है।</reply>"
        ),
    },
    {
        "clean_text": "बाड़मेर में आज रात पाळो पड़ण रो डर है कांई?",
        "noisy_asr": "बाड़मेर में आज रात पालो पड़न रो डर है काई",
        "assistant_target": (
            '<tool_call>{"intent": "weather_forecast", "district": "barmer", "day": "tonight", "event": "frost"}</tool_call>\n'
            "<reply>आज रात बाड़मेर में तापमान सात डिग्री रहण रो अनुमान है, पाळा रो खतरा कम है।</reply>"
        ),
    },
    {
        "clean_text": "नागौर में आज लू चालसी के मौसम ठीक रहसी?",
        "noisy_asr": "ना गोर में आज लु चालसी के मोसम ठीक रहसी",
        "assistant_target": (
            '<tool_call>{"intent": "weather_forecast", "district": "nagaur", "day": "today", "event": "heatwave"}</tool_call>\n'
            "<reply>आज नागौर में दोपहर ने तेज गर्मी अर लू चालण री चेतावनी है, सिंचाई शाम ने करजो।</reply>"
        ),
    },
    {
        "clean_text": "सीकर में आवण वाळा तीन दिन ओळा पड़सी कांई?",
        "noisy_asr": "सीकर में आवन वाला तीन दिन ओला पड़सी काई",
        "assistant_target": (
            '<tool_call>{"intent": "weather_forecast", "district": "sikar", "days": 3, "event": "hail"}</tool_call>\n'
            "<reply>सीकर में अगले तीन दिन मौसम साफ रहसी, ओळा या भारी बारिश री कोई चेतावनी कोनी।</reply>"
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
            "<reply>प्रधानमंत्री फसल बीमा योजना में फसल नुकसान री सूचना बहत्तर घंटा के अंदर बीमा कंपनी या हेल्पलाइन पे देणी जरूरी है।</reply>"
        ),
    },
    {
        "clean_text": "राजस्थान तारबंदी योजना में खेत री बाड़ पे कितनी सब्सिडी मिलै?",
        "noisy_asr": "राजस्थान तार बंदी योजना में खेत री बाड़ पे कितनी सब्सिडी मिले",
        "assistant_target": (
            '<tool_call>{"intent": "govt_scheme", "scheme": "tarbandi", "query": "subsidy"}</tool_call>\n'
            "<reply>राजस्थान तारबंदी योजना में छोटे किसान ने साठ परसेंट तक या अधिकतम अड़तालीस हजार रुपया अनुदान मिलै है।</reply>"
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
            "<reply>जीरा में चरमा रोग खातिर मैन्कोजेब दो ग्राम प्रति लीटर पानी में घोल के शाम ने छिड़काव करो अर ज्यादा सिंचाई रोको।</reply>"
        ),
    },
    {
        "clean_text": "सरसों में चेपा लाग गयो है, बचाव रो उपाय बताओ।",
        "noisy_asr": "सरसो में चे पा लाग गयो है बचाओ रो उपाय बताओ",
        "assistant_target": (
            '<tool_call>{"intent": "crop_advisory", "crop": "sarson", "issue": "aphids"}</tool_call>\n'
            "<reply>सरसों में चेपा रोकण खातिर इमिडाक्लोप्रिड आधा एमएल प्रति लीटर पानी में मिलाकर शाम के समय छिड़काव करजो।</reply>"
        ),
    },
    {
        "clean_text": "गेहूं में पहली सिंचाई कद करणी चाहिजे?",
        "noisy_asr": "गेहू में पेहली सिचाई कद करनी चाहिजे",
        "assistant_target": (
            '<tool_call>{"intent": "crop_advisory", "crop": "wheat", "issue": "first_irrigation"}</tool_call>\n'
            "<reply>गेहूं में पहली सिंचाई बुवाई के इक्कीस दिन बाद सीआरआई अवस्था पे करणी सबसे बढ़िया रहै है।</reply>"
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


def render_chat(tokenizer: Any, messages: Sequence[Dict[str, str]], add_generation_prompt: bool) -> str:
    """
    Render chat messages using the tokenizer's template with Qwen3 `enable_thinking=False`
    compatibility and fallback system-prompt folding for templates without a system role.
    """
    for kwargs in (
        {"tokenize": False, "add_generation_prompt": add_generation_prompt, "enable_thinking": False},
        {"tokenize": False, "add_generation_prompt": add_generation_prompt},
    ):
        try:
            return tokenizer.apply_chat_template(list(messages), **kwargs)
        except TypeError:
            continue
        except Exception:
            break

    if messages and messages[0]["role"] == "system" and len(messages) >= 2:
        folded = [
            {"role": "user", "content": f"{messages[0]['content']}\n\n{messages[1]['content']}"},
            *messages[2:],
        ]
        return tokenizer.apply_chat_template(
            folded, tokenize=False, add_generation_prompt=add_generation_prompt
        )
    return tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=add_generation_prompt
    )


def build_sft_example(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    max_seq_len: int = 1024,
) -> Optional[Dict[str, Any]]:
    """
    Tokenize a single chat dialogue and construct exact assistant-only `-100` labels.

    Invariants enforced:
      - `add_special_tokens=False` on already-templated strings (avoids double `<bos>`).
      - `assert full_ids[:len(prompt_ids)] == prompt_ids` (catches silent BPE boundary merges).
      - Assistant tokens INCLUDING `<end_of_turn>` remain supervised (`label != -100`).
    """
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("SFT messages must end with an 'assistant' turn")

    prompt_str = render_chat(tokenizer, messages[:-1], add_generation_prompt=True)
    full_str = render_chat(tokenizer, messages, add_generation_prompt=False)

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    full_ids = tokenizer.encode(full_str, add_special_tokens=False)

    assert (
        full_ids[: len(prompt_ids)] == prompt_ids
    ), "Boundary merge detected between prompt and assistant tokens!"

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    supervised_tokens = sum(1 for lab in labels if lab != -100)
    if supervised_tokens == 0:
        return None

    assistant_utf8_bytes = len(messages[-1]["content"].encode("utf-8"))
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "prompt_len": len(prompt_ids),
        "supervised_tokens": supervised_tokens,
        "assistant_utf8_bytes": assistant_utf8_bytes,
    }


class FarmerSFTDataset(Dataset):
    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        input_field: str = "noisy_asr",
        target_field: str = "assistant_target",
        system_prompt: str = SYSTEM_PROMPT,
        max_seq_len: int = 1024,
    ) -> None:
        self.examples: List[Dict[str, Any]] = []
        self.dropped_truncated = 0

        for rec in records:
            if "messages" in rec:
                msgs = rec["messages"]
            else:
                if input_field not in rec:
                    raise KeyError(
                        f"Record missing input_field={input_field!r}; available keys={list(rec.keys())}"
                    )
                if target_field not in rec:
                    raise KeyError(
                        f"Record missing target_field={target_field!r}; available keys={list(rec.keys())}"
                    )
                msgs = [
                    {"role": "system", "content": rec.get("system_prompt", system_prompt)},
                    {"role": "user", "content": rec[input_field]},
                    {"role": "assistant", "content": rec[target_field]},
                ]

            ex = build_sft_example(tokenizer, msgs, max_seq_len=max_seq_len)
            if ex is None:
                self.dropped_truncated += 1
                continue
            self.examples.append(ex)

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
        batch_ids, batch_mask, batch_labels = [], [], []
        utf8_bytes = 0
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
            utf8_bytes += int(f.get("assistant_utf8_bytes", 0))

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "assistant_utf8_bytes": utf8_bytes,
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


@torch.no_grad()
def evaluate_sft(
    model: Any,
    val_loader: DataLoader,
    device: str,
    autocast_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """Compute exact token-weighted validation CE loss and Bits Per Byte (BPB)."""
    was_training = model.training
    model.eval()

    total_nll_nats = 0.0
    total_supervised_tokens = 0
    total_utf8_bytes = 0

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        # Count exact shifted target tokens that contribute to CE loss (`labels[:, 1:] != -100`)
        n_tokens = int((labels[:, 1:] != -100).sum().item())
        if n_tokens == 0:
            continue

        with _autocast_ctx(device, autocast_dtype):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        total_nll_nats += float(out.loss.item()) * n_tokens
        total_supervised_tokens += n_tokens
        total_utf8_bytes += int(batch["assistant_utf8_bytes"])

    mean_ce = total_nll_nats / max(1, total_supervised_tokens)
    bpb = compute_bpb(total_nll_nats, total_utf8_bytes)

    if was_training:
        model.train()

    return {
        "val_ce_loss": round(mean_ce, 5),
        "val_bpb": round(bpb, 5),
        "val_supervised_tokens": total_supervised_tokens,
    }


def train_sft(args: argparse.Namespace) -> Dict[str, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best_adapter"

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    bf16_ok = use_cuda and native_bf16_supported()

    if args.dtype == "fp32":
        base_dtype = torch.float32
        autocast_dtype = None
    elif args.dtype == "bf16":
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

    print(
        f"[env] mode={args.mode} | model={args.model_id} | device={device} | "
        f"input_field={args.input_field} | base_dtype={base_dtype} | autocast={autocast_dtype}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if args.train_jsonl:
        train_recs = load_jsonl(Path(args.train_jsonl))
        val_recs = load_jsonl(Path(args.val_jsonl)) if args.val_jsonl else train_recs[-max(2, len(train_recs) // 10) :]
    else:
        # Built-in 20 farmer examples (16 train / 4 val) for fast zero-dependency dry runs
        train_recs = DUMMY_FARMER_EXAMPLES[:16]
        val_recs = DUMMY_FARMER_EXAMPLES[16:]

    train_ds = FarmerSFTDataset(
        train_recs,
        tokenizer=tokenizer,
        input_field=args.input_field,
        max_seq_len=args.max_seq_len,
    )
    val_ds = FarmerSFTDataset(
        val_recs,
        tokenizer=tokenizer,
        input_field=args.input_field,
        max_seq_len=args.max_seq_len,
    )
    print(f"[data] Ready: train={len(train_ds)}, val={len(val_ds)}")

    collator = CausalLMSFTCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=base_dtype,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_r = args.lora_r if args.lora_r is not None else (16 if args.mode == "dryrun" else 32)
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else lora_r * 2
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    # Keep trainable LoRA weights in FP32 so small AdamW updates never suffer BF16 rounding stagnation
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    model.print_trainable_parameters()
    model.to(device)

    epochs = args.epochs if args.epochs is not None else (1 if args.mode == "dryrun" else 3)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_opt_steps = args.max_steps if args.max_steps is not None else steps_per_epoch * epochs
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio)) if total_opt_steps > 2 else 0

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_opt_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    history: List[Dict[str, Any]] = []
    base_val = evaluate_sft(model, val_loader, device=device, autocast_dtype=autocast_dtype)
    print(f"[eval epoch=0] val_ce={base_val['val_ce_loss']:.4f} | val_bpb={base_val['val_bpb']:.4f}")
    history.append({"epoch": 0, "train_loss": None, "val": base_val})

    best_val_ce = base_val["val_ce_loss"]
    global_opt_step = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_steps = 0

        for batch_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with _autocast_ctx(device, autocast_dtype):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss / args.grad_accum

            if use_grad_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item() * args.grad_accum)
            micro_steps += 1

            is_update = (batch_idx % args.grad_accum == 0) or (batch_idx == len(train_loader))
            if is_update:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                if use_grad_scaler:
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    step_ran = scaler.get_scale() >= scale_before
                else:
                    optimizer.step()
                    step_ran = True
                if step_ran:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if global_opt_step == 1 or global_opt_step % args.log_every == 0:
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
        val_metrics = evaluate_sft(model, val_loader, device=device, autocast_dtype=autocast_dtype)
        print(
            f"[eval epoch={epoch}] train_loss={avg_train_loss:.4f} | "
            f"val_ce={val_metrics['val_ce_loss']:.4f} | val_bpb={val_metrics['val_bpb']:.4f}"
        )
        history.append({"epoch": epoch, "train_loss": round(avg_train_loss, 5), "val": val_metrics})

        if val_metrics["val_ce_loss"] <= best_val_ce or not best_dir.exists():
            best_val_ce = min(best_val_ce, val_metrics["val_ce_loss"])
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(f"  ✓ Saved best adapter -> {best_dir}")

        if args.max_steps is not None and global_opt_step >= args.max_steps:
            break

    payload = {
        "model_id": args.model_id,
        "mode": args.mode,
        "input_field": args.input_field,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "global_opt_steps": global_opt_step,
        "best_val_ce": round(best_val_ce, 5),
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "history": history,
    }
    metrics_path = out_dir / "sft_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hub_repo, repo_type="model", private=not args.public_hub, exist_ok=True)
        api.upload_folder(folder_path=str(best_dir), repo_id=args.hub_repo, repo_type="model")
        api.upload_file(
            path_or_fileobj=str(metrics_path),
            path_in_repo=f"artifacts/{metrics_path.name}",
            repo_id=args.hub_repo,
            repo_type="model",
        )
        print(f"✓ Pushed adapter + metrics to https://huggingface.co/{args.hub_repo}")

    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assistant-only -100 masked LoRA SFT for Gemma-3-4B-IT (Clean-SFT & Noisy-ASR-SFT)."
    )
    parser.add_argument("--mode", choices=["dryrun", "lora_bf16"], default="dryrun")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-jsonl", default=None)
    parser.add_argument("--val-jsonl", default=None)
    parser.add_argument("--input-field", default="noisy_asr", choices=["clean_text", "noisy_asr"])
    parser.add_argument("--max-seq-len", type=int, default=1024)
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
