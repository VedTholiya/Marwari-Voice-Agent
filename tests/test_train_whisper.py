"""Offline unit tests for WhisperVAANIDataset, WhisperDataCollator, and tiny-Whisper train/eval step."""

from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import WhisperConfig, WhisperForConditionalGeneration

from src.asr.train_whisper import (
    WhisperDataCollator,
    WhisperVAANIDataset,
    build_synthetic_splits,
    configure_whisper_generation,
    evaluate_whisper,
    write_jsonl,
)


class _DummyFeatureExtractor:
    def __call__(self, array, sampling_rate=16_000):
        # Return deterministic (1, 80, 3000) feature tensor matching tiny WhisperConfig
        feat = np.zeros((80, 3000), dtype=np.float32)
        feat[0, 0] = float(np.mean(array))
        return SimpleNamespace(input_features=[feat])

    def pad(self, features, return_tensors="pt"):
        stacked = np.stack([f["input_features"] for f in features], axis=0)
        return {"input_features": torch.from_numpy(stacked)}


class _DummyTokenizer:
    bos_token_id = 50258
    eos_token_id = 50257
    pad_token_id = 50257
    prefix_tokens = None

    def __call__(self, text: str):
        # Simple deterministic char-based encoding framed by BOS..EOS
        body = [100 + (ord(ch) % 200) for ch in text[:12]]
        return SimpleNamespace(input_ids=[self.bos_token_id, *body, self.eos_token_id])

    def pad(self, features, return_tensors="pt"):
        max_len = max(len(f["input_ids"]) for f in features)
        ids = []
        masks = []
        for f in features:
            seq = list(f["input_ids"])
            pad_n = max_len - len(seq)
            ids.append(seq + [self.pad_token_id] * pad_n)
            masks.append([1] * len(seq) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def batch_decode(self, pred_ids, skip_special_tokens=True, **kwargs):
        return ["आज नागौर मंडी में जीरा रो भाव" for _ in range(len(pred_ids))]


class _DummyProcessor:
    def __init__(self):
        self.feature_extractor = _DummyFeatureExtractor()
        self.tokenizer = _DummyTokenizer()

    def batch_decode(self, pred_ids, skip_special_tokens=True, **kwargs):
        return self.tokenizer.batch_decode(
            pred_ids, skip_special_tokens=skip_special_tokens, **kwargs
        )


def test_whisper_dataset_drops_labels_over_448_limit():
    proc = _DummyProcessor()
    train_recs, _, _ = build_synthetic_splits(num_speakers_per_lang=2, clips_per_speaker=2)

    # Set max_label_tokens=5 so normal ~14-token transcripts get filtered out cleanly
    ds_strict = WhisperVAANIDataset(train_recs, proc, max_label_tokens=5)
    assert len(ds_strict) == 0
    assert ds_strict.dropped_too_long_labels == len(train_recs)

    ds_ok = WhisperVAANIDataset(train_recs, proc, max_label_tokens=448)
    assert len(ds_ok) == len(train_recs)
    assert ds_ok.dropped_too_long_labels == 0


def test_whisper_collator_strips_bos_and_masks_padding_to_minus_100():
    proc = _DummyProcessor()
    collator = WhisperDataCollator(processor=proc, bos_token_id=50258, include_metadata=True)

    f1 = {
        "input_features": np.zeros((80, 3000), dtype=np.float32),
        "labels": [50258, 101, 102, 50257],
        "transcript": "नागौर",
        "speaker_id": "110001",
        "language": "Marwari",
        "district": "Nagaur",
        "duration": 1.0,
    }
    f2 = {
        "input_features": np.zeros((80, 3000), dtype=np.float32),
        "labels": [50258, 101, 102, 103, 104, 50257],
        "transcript": "नागौर मंडी",
        "speaker_id": "110002",
        "language": "Marwari",
        "district": "Nagaur",
        "duration": 1.5,
    }

    batch = collator([f1, f2])
    assert tuple(batch["input_features"].shape) == (2, 80, 3000)
    # Leading BOS (50258) stripped -> max length 6 - 1 = 5
    assert tuple(batch["labels"].shape) == (2, 5)
    assert int((batch["labels"][0] == -100).sum()) == 2
    assert int((batch["labels"][1] == -100).sum()) == 0
    assert 50258 not in batch["labels"].tolist()[0]
    assert batch["speaker_ids"] == ["110001", "110002"]


def test_tiny_whisper_forward_backward_and_error_jsonl_export(tmp_path):
    proc = _DummyProcessor()
    train_recs, val_recs, summary = build_synthetic_splits(
        num_speakers_per_lang=2, clips_per_speaker=2, val_ratio=0.5, seed=7
    )
    assert summary["speaker_overlap"] == 0

    train_ds = WhisperVAANIDataset(train_recs, proc)
    val_ds = WhisperVAANIDataset(val_recs, proc)

    cfg = WhisperConfig(
        vocab_size=51000,
        num_mel_bins=80,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        d_model=32,
        decoder_start_token_id=50258,
        bos_token_id=50258,
        eos_token_id=50257,
        pad_token_id=50257,
        max_source_positions=1500,
        max_target_positions=64,
    )
    model = WhisperForConditionalGeneration(cfg)
    configure_whisper_generation(model)
    model.config.use_cache = False

    train_loader = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=False,
        collate_fn=WhisperDataCollator(proc, bos_token_id=50258),
    )
    batch = next(iter(train_loader))
    out = model(input_features=batch["input_features"], labels=batch["labels"])
    assert torch.isfinite(out.loss)
    out.loss.backward()

    val_loader = DataLoader(
        val_ds,
        batch_size=2,
        shuffle=False,
        collate_fn=WhisperDataCollator(proc, bos_token_id=50258, include_metadata=True),
    )
    metrics, errors = evaluate_whisper(
        model=model,
        processor=proc,
        val_loader=val_loader,
        device="cpu",
        max_new_tokens=8,
    )
    assert metrics["num_clips"] == len(val_ds)
    assert 0.0 <= metrics["sfr"] <= 1.0
    assert len(errors) == len(val_ds)
    assert {"speaker_id", "clean_ref", "whisper_hyp", "word_edits", "cer", "sfr"} <= set(
        errors[0].keys()
    )

    out_jsonl = tmp_path / "heldout_val_asr_errors.jsonl"
    write_jsonl(errors, out_jsonl)
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == len(val_ds)
    assert "Marwari" in metrics["by_language"]
    assert "Nagaur" in metrics["by_district"]
    assert "Marwari/Nagaur" in metrics["by_language_district"]


def test_select_validation_wer_prefers_marwari_and_falls_back_to_all():
    from src.asr.train_whisper import _compute_grouped_metrics, _select_validation_wer

    records = [
        {
            "language": "Marwari",
            "district": "Nagaur",
            "seen_in_train_image": True,
            "clean_ref": "आज नागौर मंडी भाव",
            "whisper_hyp": "आज नागौर मंडी भाव",
        },
        {
            "language": "Marwari",
            "district": "Churu",
            "seen_in_train_image": False,
            "clean_ref": "चूरू मंडी चणा भाव",
            "whisper_hyp": "चूरू मंडी गेहूं भाव",
        },
        {
            "language": "Rajasthani",
            "district": "Churu",
            "seen_in_train_image": False,
            "clean_ref": "आज मौसम साफ है",
            "whisper_hyp": "आज मौसम खराब है",
        },
    ]
    grouped = _compute_grouped_metrics(records)
    assert set(grouped["by_language"].keys()) == {"Marwari", "Rajasthani"}
    assert set(grouped["by_district"].keys()) == {"Churu", "Nagaur"}
    assert set(grouped["by_language_district"].keys()) == {
        "Marwari/Churu",
        "Marwari/Nagaur",
        "Rajasthani/Churu",
    }
    assert set(grouped["by_reference_image_seen"].keys()) == {"seen_in_train", "unseen_in_train"}
    assert grouped["by_language_district"]["Marwari/Nagaur"]["wer"] == 0.0
    assert grouped["by_language_district"]["Marwari/Churu"]["wer"] == 0.25

    val_metrics = {"wer": 0.2, **grouped}
    sel_wer, sel_name = _select_validation_wer(val_metrics, "Marwari")
    assert sel_name == "val_wer:Marwari"
    assert sel_wer == grouped["by_language"]["Marwari"]["wer"]

    fallback_wer, fallback_name = _select_validation_wer(val_metrics, "Gujarati")
    assert fallback_name == "val_wer:all"
    assert fallback_wer == 0.2
