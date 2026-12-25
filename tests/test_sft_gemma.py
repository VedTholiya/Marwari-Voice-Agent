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


def test_build_sft_example_rejects_truncated_assistant_target():
    tok = _DummyChatTokenizer()
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "आज नागौर मंडी में जीरा रो भाव बताओ"},
        {
            "role": "assistant",
            "content": '<tool_call>{"intent": "mandi_price", "crop": "jeera"}</tool_call>\n<reply>बाईस हजार रुपया।</reply>',
        },
    ]
    full = build_sft_example(tok, msgs, max_seq_len=1024)
    assert full is not None
    # Truncating mid-assistant must return None rather than training on cut JSON / understated BPB
    truncated = build_sft_example(tok, msgs, max_seq_len=full["prompt_len"] + 10)
    assert truncated is None


def test_evaluate_sft_rejects_empty_validation():
    from torch.utils.data import DataLoader
    from src.slm.sft_gemma import evaluate_sft

    empty_loader = DataLoader([], batch_size=2)
    with pytest.raises(ValueError, match="zero supervised"):
        evaluate_sft(torch.nn.Linear(4, 4), empty_loader, device="cpu")


def test_resolve_sft_records_blocks_leakage_and_production_dummy_fallback(tmp_path):
    from src.slm.sft_gemma import resolve_sft_records

    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in DUMMY_FARMER_EXAMPLES[:10]) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in DUMMY_FARMER_EXAMPLES[10:12]) + "\n",
        encoding="utf-8",
    )

    # Production mode MUST reject missing train or missing val JSONL
    with pytest.raises(ValueError, match="train-jsonl"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=None, val_jsonl=None)
    with pytest.raises(ValueError, match="val-jsonl"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(train_path), val_jsonl=None)

    # Validation-only must raise
    with pytest.raises(ValueError, match="val-jsonl"):
        resolve_sft_records(mode="dryrun", train_jsonl=None, val_jsonl=str(val_path))

    # Dryrun with train_jsonl and omitted val_jsonl must split DISJOINTLY (zero overlap!)
    tr, va = resolve_sft_records(mode="dryrun", train_jsonl=str(train_path), val_jsonl=None)
    assert len(tr) + len(va) == 10
    assert {r["clean_text"] for r in tr}.isdisjoint({r["clean_text"] for r in va})

    # Same file passed for both train and val MUST be rejected
    with pytest.raises(ValueError, match="same file"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(train_path), val_jsonl=str(train_path))

    # Distinct files containing an overlapping example MUST be rejected
    overlap_val = tmp_path / "overlap_val.jsonl"
    overlap_val.write_text(
        json.dumps(DUMMY_FARMER_EXAMPLES[0], ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(train_path), val_jsonl=str(overlap_val))

    # Codex B2 / Claude M1: Identical clean_text with DIFFERENT id/split metadata MUST be rejected!
    meta_train = tmp_path / "meta_train.jsonl"
    meta_val = tmp_path / "meta_val.jsonl"
    meta_train.write_text(
        json.dumps(
            {
                "id": "a",
                "split": "train",
                "intent": "mandi_price",
                "scenario_group": "mandi_pair_methi_didwana",
                "clean_text": "डीडवाना मंडी में आज मेथी रो भाव बताओ",
                "noisy_asr": "डिडवाना मंडी में आज मेती रो भाओ बताओ",
                "assistant_target": "<tool_call>{}</tool_call>\n<reply>ok</reply>",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    meta_val.write_text(
        json.dumps(
            {
                "id": "b",
                "split": "val",
                "intent": "mandi_price",
                "scenario_group": "mandi_pair_til_alwar",
                "clean_text": "डीडवाना मंडी में आज मेथी रो भाव बताओ?",
                "noisy_asr": "डिडवाना मंडी में आज मेथी रो भाओ बताओ",
                "assistant_target": "<tool_call>{}</tool_call>\n<reply>ok</reply>",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlapping normalized 'clean_text'"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(meta_train), val_jsonl=str(meta_val))

    # Production mode MUST reject official_test, synth_test, raw messages, and Gold-100 leakage
    bad_test = tmp_path / "bad_test.jsonl"
    bad_test.write_text(
        json.dumps(
            {
                "id": "c",
                "split": "val",
                "partition": "official_test",
                "allow_p2_noise": False,
                "clean_text": "अलग सवाल है सा",
                "noisy_asr": "अलग सवाल हे सा",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contaminated"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(meta_train), val_jsonl=str(bad_test))

    bad_msgs = tmp_path / "bad_msgs.jsonl"
    bad_msgs.write_text(
        json.dumps(
            {
                "id": "d",
                "split": "val",
                "clean_text": "अलग सवाल दो सा",
                "noisy_asr": "अलग सवाल दो सा",
                "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbids raw 'messages'"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(meta_train), val_jsonl=str(bad_msgs))

    bad_gold = tmp_path / "bad_gold.jsonl"
    bad_gold.write_text(
        json.dumps(
            {
                "id": "g",
                "split": "val",
                "clean_text": "आज नागौर मंडी में जीरा रो भाव कांई चाल रह्यो है?",
                "noisy_asr": "आज ना गोर मंडी में जी रा रो भाओ काई चाल रह्यो है",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Gold-100"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(meta_train), val_jsonl=str(bad_gold))

    # Codex M10 / Claude Minor: missing gold_jsonl MUST fail closed in lora_bf16!
    with pytest.raises(FileNotFoundError, match="Gold-100"):
        resolve_sft_records(
            mode="lora_bf16",
            train_jsonl=str(meta_train),
            val_jsonl=str(bad_gold),
            gold_jsonl=str(tmp_path / "does_not_exist.jsonl"),
        )

    # Codex M2: Cross-view leakage (Train.noisy_asr == Val.clean_text) MUST be rejected!
    xv_train = tmp_path / "xv_train.jsonl"
    xv_val = tmp_path / "xv_val.jsonl"
    xv_train.write_text(
        json.dumps(
            {
                "id": "x1",
                "split": "train",
                "intent": "mandi_price",
                "scenario_group": "mandi_pair_methi_didwana",
                "clean_text": "डीडवाना मंडी में मेथी रो भाव बताओ",
                "noisy_asr": "डिडवाना मंडी में मेती रो भाओ बताओ",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    xv_val.write_text(
        json.dumps(
            {
                "id": "x2",
                "split": "val",
                "intent": "mandi_price",
                "scenario_group": "mandi_pair_til_alwar",
                "clean_text": "डिडवाना मंडी में मेती रो भाओ बताओ",
                "noisy_asr": "कुछ अलग सवाल है सा",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cross-view"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(xv_train), val_jsonl=str(xv_val))

    # Codex B2: Atomic (crop, mandi) overlap across compound vs single call MUST be rejected!
    ap_train = tmp_path / "ap_train.jsonl"
    ap_val = tmp_path / "ap_val.jsonl"
    ap_train.write_text(
        json.dumps(
            {
                "id": "p1",
                "split": "train",
                "intent": "mandi_price",
                "scenario_group": "mandi_cmp_jeera_merta_nagaur",
                "clean_text": "मेड़ता अर नागौर में जीरा रो भाव बताओ",
                "noisy_asr": "मेरता अर नागोर में जी रा रो भाओ बताओ",
                "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "merta,nagaur", "day": "today"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    ap_val.write_text(
        json.dumps(
            {
                "id": "p2",
                "split": "val",
                "intent": "mandi_price",
                "scenario_group": "mandi_pair_jeera_nagaur",
                "clean_text": "नागौर अनाज बाजार में जीरा रो ताजा मूल्य बताओ",
                "noisy_asr": "नागोर अनाज बाजार में जी रा रो ताजा मूल्य बताओ",
                "tool_call": {"intent": "mandi_price", "crop": "jeera", "mandi": "nagaur", "day": "today"},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="atomic"):
        resolve_sft_records(mode="lora_bf16", train_jsonl=str(ap_train), val_jsonl=str(ap_val))


def test_gemma_lora_config_excludes_vision_tower_on_multimodal_gemma3():
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, Gemma3Config
    from src.slm.sft_gemma import build_gemma_lora_config

    cfg = Gemma3Config()
    cfg.text_config.num_hidden_layers = 1
    cfg.text_config.hidden_size = 64
    cfg.text_config.intermediate_size = 128
    cfg.text_config.num_attention_heads = 2
    cfg.text_config.num_key_value_heads = 1
    cfg.text_config.head_dim = 32
    cfg.vision_config.num_hidden_layers = 1
    cfg.vision_config.hidden_size = 64
    cfg.vision_config.intermediate_size = 128
    cfg.vision_config.num_attention_heads = 2
    cfg.vision_config.image_size = 14
    cfg.vision_config.patch_size = 14

    model = AutoModelForCausalLM.from_config(cfg)
    peft_model = get_peft_model(model, build_gemma_lora_config(lora_r=4, lora_alpha=8))
    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert len(trainable) == 14
    assert not any("vision_tower" in n for n in trainable)


def test_compute_training_schedule_reaches_requested_max_steps_in_dryrun():
    from src.slm.sft_gemma import compute_training_schedule

    # 16 dummy examples, batch_size=2 -> 8 microbatches, grad_accum=4 -> 2 steps/epoch.
    # Asking for max_steps=5 with default epochs=None must schedule 3 epochs (>= 5 steps) with warmup=0.
    epochs, total_steps, warmup_steps = compute_training_schedule(
        num_batches=8, grad_accum=4, epochs=None, max_steps=5, mode="dryrun", warmup_ratio=0.05
    )
    assert epochs == 3
    assert total_steps == 5
    assert warmup_steps == 0

    # Codex minor: explicit epochs=1 with max_steps=100 over 10 batches must cap total_steps at 10
    ep2, tot2, _ = compute_training_schedule(
        num_batches=10, grad_accum=1, epochs=1, max_steps=100, mode="dryrun", warmup_ratio=0.05
    )
    assert ep2 == 1 and tot2 == 10


def test_train_sft_end_to_end_reaches_5_steps_excludes_vision_and_overwrites_stale_adapter(
    tmp_path, monkeypatch
):
    from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3Config
    from src.slm import sft_gemma as sg

    class _SavableDummyTokenizer(_DummyChatTokenizer):
        def save_pretrained(self, save_dir):
            from pathlib import Path
            Path(save_dir).joinpath("tokenizer_config.json").write_text("{}", encoding="utf-8")

    cfg = Gemma3Config()
    cfg.text_config.vocab_size = 300
    cfg.text_config.num_hidden_layers = 1
    cfg.text_config.hidden_size = 64
    cfg.text_config.intermediate_size = 128
    cfg.text_config.num_attention_heads = 2
    cfg.text_config.num_key_value_heads = 1
    cfg.text_config.head_dim = 32
    cfg.vision_config.num_hidden_layers = 1
    cfg.vision_config.hidden_size = 64
    cfg.vision_config.intermediate_size = 128
    cfg.vision_config.num_attention_heads = 2
    cfg.vision_config.image_size = 14
    cfg.vision_config.patch_size = 14
    tiny_model = AutoModelForCausalLM.from_config(cfg)

    stale_dir = tmp_path / "best_adapter"
    stale_dir.mkdir(parents=True)
    stale_marker = stale_dir / "stale_from_clean_sft.txt"
    stale_marker.write_text("stale", encoding="utf-8")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _SavableDummyTokenizer()))
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", classmethod(lambda cls, *a, **kw: tiny_model))

    args = sg.parse_args(
        [
            "--mode",
            "dryrun",
            "--dtype",
            "fp32",
            "--device",
            "cpu",
            "--max-steps",
            "5",
            "--batch-size",
            "2",
            "--grad-accum",
            "4",
            "--lora-r",
            "4",
            "--output-dir",
            str(tmp_path),
        ]
    )
    payload = sg.train_sft(args)
    assert payload["global_opt_steps"] == 5
    assert payload["best_epoch"] >= 1
    assert "baseline_val_ce" in payload and "improved_over_baseline" in payload
    assert not stale_marker.exists()
    assert (stale_dir / "adapter_config.json").exists()

    # Verify saved best_val_ce matches the actual best trained epoch (not baseline)
    trained_ces = [h["val"]["val_ce_loss"] for h in payload["history"] if h["epoch"] > 0]
    assert payload["best_val_ce"] == pytest.approx(min(trained_ces))
    # Claude M3 & Codex M7: verify BOTH clean and noisy val metrics + content-only BPB are logged!
    assert payload["best_val_clean"] is not None
    assert payload["best_val_noisy"] is not None
    assert "val_content_bpb" in payload["best_val_clean"]
    assert "val_content_bpb" in payload["best_val_noisy"]
    assert payload["retained_train_ids"] and payload["train_targets_sha256"]


def test_two_step_multi_turn_masking_zero_gradient_on_tool_result():
    tok = _DummyChatTokenizer()
    two_step_rec = {
        "clean_text": "आज नागौर मंडी में जीरा रो भाव कांई है?",
        "noisy_asr": "आज ना गोर मंडी में जी रा रो भाओ काई है",
        "tool_call_text": '<tool_call>{"intent":"mandi_price","crop":"jeera","mandi":"nagaur","day":"today"}</tool_call>',
        "tool_result_text": '<tool_result>{"status":"ok","quotes":[{"mandi":"nagaur","crop":"jeera","modal_price":24500}]}</tool_result>',
        "reply_text": "<reply>आज नागौर मंडी में जीरा रो औसत भाव 24500 रुपया क्विंटल है।</reply>",
    }
    clarify_rec = {
        "clean_text": "आज रो भाव बताओ",
        "noisy_asr": "आज रो भाओ बताओ",
        "tool_call_text": '<tool_call>{"intent":"clarify","missing":["crop","mandi"]}</tool_call>',
        "tool_result_text": None,
        "reply_text": "<reply>कृपया फसल अर मंडी रो नाम बताओ सा।</reply>",
    }

    # _DummyChatTokenizer is 1-token-per-char; use max_seq_len=2048 so full 5-turn char string fits
    ds_noisy = FarmerSFTDataset([two_step_rec, clarify_rec], tokenizer=tok, input_field="noisy_asr", max_seq_len=2048)
    ds_clean = FarmerSFTDataset([two_step_rec, clarify_rec], tokenizer=tok, input_field="clean_text", max_seq_len=2048)
    assert len(ds_noisy) == 2 and len(ds_clean) == 2
    assert ds_noisy[0]["assistant_turns"] == 2
    assert ds_noisy[1]["assistant_turns"] == 1
    assert ds_noisy[0]["input_ids"] != ds_clean[0]["input_ids"]

    # Confirm the middle <tool_result> turn is strictly -100 while BOTH assistant turns are unmasked
    ex0 = ds_noisy[0]
    labels = ex0["labels"]
    # Transition count: -100 -> supervised (Turn 1) -> -100 (<tool_result>) -> supervised (Turn 2)
    transitions = sum(
        1 for a, b in zip(labels, labels[1:]) if (a == -100) != (b == -100)
    )
    assert transitions == 3, f"Expected 3 mask transitions for 2-step turn, got {transitions}"

    # Verify exact zero gradient leakage on ALL masked positions (including <tool_result>)
    collator = CausalLMSFTCollator(pad_token_id=tok.pad_token_id)
    batch = collator([ds_noisy[0], ds_noisy[1]])
    B, T = batch["input_ids"].shape
    V = 300
    torch.manual_seed(42)
    logits = torch.randn(B, T, V, requires_grad=True)
    loss = F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, V),
        batch["labels"][:, 1:].contiguous().view(-1),
        ignore_index=-100,
    )
    loss.backward()
    grad_norms = logits.grad.norm(dim=-1)
    masked_pos = batch["labels"][:, 1:] == -100
    assert grad_norms[:, :-1][masked_pos].max().item() == 0.0
    assert grad_norms[:, :-1][~masked_pos].min().item() > 0.0


def test_paired_eligibility_filter_and_intent_driven_two_step_contract():
    from src.slm.sft_gemma import build_two_step_messages

    tok = _DummyChatTokenizer()
    # Action intent missing tool_result_text MUST raise
    with pytest.raises(ValueError, match="requires non-empty 'tool_result_text'"):
        build_two_step_messages(
            {
                "id": "x1",
                "intent": "mandi_price",
                "clean_text": "q",
                "noisy_asr": "q",
                "tool_call_text": '<tool_call>{"intent":"mandi_price"}</tool_call>',
                "tool_result_text": None,
                "reply_text": "<reply>r</reply>",
            }
        )
    # Non-action intent with tool_result_text MUST raise
    with pytest.raises(ValueError, match="must not include 'tool_result_text'"):
        build_two_step_messages(
            {
                "id": "x2",
                "intent": "clarify",
                "clean_text": "q",
                "noisy_asr": "q",
                "tool_call_text": '<tool_call>{"intent":"clarify","missing":["crop"]}</tool_call>',
                "tool_result_text": "<tool_result>{}</tool_result>",
                "reply_text": "<reply>r</reply>",
            }
        )

    # Codex B6 / Claude M11: Asymmetric length records -> paired filter retains exact same IDs!
    short_ok = {
        "id": "rec_keep",
        "clean_text": "जीरा भाव",
        "noisy_asr": "जी रा भाओ",
        "assistant_target": "<tool_call>{}</tool_call>\n<reply>ok</reply>",
    }
    long_noisy = {
        "id": "rec_drop_noisy",
        "clean_text": "जीरा भाव",
        "noisy_asr": "जी रा " * 80,
        "assistant_target": "<tool_call>{}</tool_call>\n<reply>ok</reply>",
    }
    long_clean = {
        "id": "rec_drop_clean",
        "clean_text": "जीरा " * 80,
        "noisy_asr": "जी रा भाओ",
        "assistant_target": "<tool_call>{}</tool_call>\n<reply>ok</reply>",
    }
    recs = [short_ok, long_noisy, long_clean]
    # Without paired filter, clean vs noisy retain DIFFERENT IDs (reproduces B6/M11!)
    ds_clean_unpaired = FarmerSFTDataset(recs, tokenizer=tok, input_field="clean_text", max_seq_len=700, require_paired_fit=False)
    ds_noisy_unpaired = FarmerSFTDataset(recs, tokenizer=tok, input_field="noisy_asr", max_seq_len=700, require_paired_fit=False)
    assert ds_clean_unpaired.retained_ids == ["rec_keep", "rec_drop_noisy"]
    assert ds_noisy_unpaired.retained_ids == ["rec_keep", "rec_drop_clean"]

    # With require_paired_fit=True, BOTH arms retain the exact same intersection and target hash!
    ds_clean = FarmerSFTDataset(recs, tokenizer=tok, input_field="clean_text", max_seq_len=700, require_paired_fit=True)
    ds_noisy = FarmerSFTDataset(recs, tokenizer=tok, input_field="noisy_asr", max_seq_len=700, require_paired_fit=True)
    assert ds_clean.retained_ids == ["rec_keep"]
    assert ds_noisy.retained_ids == ["rec_keep"]
    assert ds_clean.targets_sha256 == ds_noisy.targets_sha256
    assert ds_clean.dropped_truncated == 2 and ds_noisy.dropped_truncated == 2
