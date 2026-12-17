"""Offline unit tests for assistant-only -100 label masking, zero gradient leakage, and BPB."""

import json
import math

import pytest
import torch
import torch.nn.functional as F

from src.slm.sft_gemma import (
    DUMMY_FARMER_EXAMPLES,
    CausalLMSFTCollator,
    FarmerSFTDataset,
    build_sft_example,
    compute_bpb,
)


class _DummyChatTokenizer:
    """Deterministic char-level chat tokenizer mimicking Gemma's <start_of_turn>/<end_of_turn>."""

    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        assert tokenize is False
        parts = ["<bos>"]
        for m in messages:
            role = "model" if m["role"] == "assistant" else m["role"]
            parts.append(f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n")
        if add_generation_prompt:
            parts.append("<start_of_turn>model\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = True):
        # Verify caller always passes add_special_tokens=False!
        assert add_special_tokens is False
        return [10 + (ord(ch) % 240) for ch in text]


def test_dummy_farmer_examples_cover_all_6_locked_intents():
    assert len(DUMMY_FARMER_EXAMPLES) == 20
    intents = set()
    for ex in DUMMY_FARMER_EXAMPLES:
        assert ex["clean_text"] and ex["noisy_asr"]
        target = ex["assistant_target"]
        assert "<tool_call>" in target and "</tool_call>" in target
        assert "<reply>" in target and "</reply>" in target
        tool_json = target.split("<tool_call>")[1].split("</tool_call>")[0]
        parsed = json.loads(tool_json)
        intents.add(parsed["intent"])

    assert intents == {
        "mandi_price",
        "weather_forecast",
        "govt_scheme",
        "crop_advisory",
        "clarify",
        "out_of_scope",
    }


def test_sft_masking_zero_gradient_leakage_into_prompt_and_padding():
    tok = _DummyChatTokenizer()
    ds = FarmerSFTDataset(DUMMY_FARMER_EXAMPLES[:2], tokenizer=tok, input_field="noisy_asr")
    collator = CausalLMSFTCollator(pad_token_id=tok.pad_token_id)
    batch = collator([ds[0], ds[1]])

    input_ids = batch["input_ids"]
    labels = batch["labels"]
    B, T = input_ids.shape
    V = 300

    torch.manual_seed(0)
    logits = torch.randn(B, T, V, requires_grad=True)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    loss = F.cross_entropy(shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100)
    loss.backward()

    grad_norms = logits.grad.norm(dim=-1)
    masked_pos = labels[:, 1:] == -100
    assert masked_pos.any() and (~masked_pos).any()

    max_masked_grad = grad_norms[:, :-1][masked_pos].max().item()
    min_target_grad = grad_norms[:, :-1][~masked_pos].min().item()
    assert max_masked_grad == 0.0
    assert min_target_grad > 0.0


def test_build_sft_example_keeps_end_of_turn_unmasked():
    tok = _DummyChatTokenizer()
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "जीरा भाव"},
        {"role": "assistant", "content": '<tool_call>{"intent": "clarify"}</tool_call>\n<reply>कौनसी मंडी?</reply>'},
    ]
    ex = build_sft_example(tok, msgs)
    assert ex is not None
    # Prompt portion is strictly -100; last token (<end_of_turn>\n) is strictly unmasked!
    p = ex["prompt_len"]
    assert all(x == -100 for x in ex["labels"][:p])
    assert all(x != -100 for x in ex["labels"][p:])
    assert ex["labels"][-1] == ex["input_ids"][-1]


def test_compute_bpb_matches_exact_formula():
    # If NLL = 100 * ln(2) nats over 50 UTF-8 bytes -> exact BPB = 2.0 bits/byte
    assert compute_bpb(100.0 * math.log(2.0), 50) == pytest.approx(2.0)
