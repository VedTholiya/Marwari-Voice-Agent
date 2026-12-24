"""
Production Whisper Fine-Tuning Pipeline for Marwari + Rajasthani VAANI (Zero Black Boxes).

Supports:
  - `--mode dryrun`    : Fast LoRA smoke test (Colab T4 / MI300X P0 / local CPU) on a small clip slice.
  - `--mode full_bf16` : Full 809M BF16-autocast fine-tuning on AMD MI300X (FP32 master weights +
                         BF16 MatrixCore autocast -> ~19 GB / 192 GB VRAM, zero BF16 lr=1e-5 rounding
                         stagnation).

Key verified production invariants baked in:
  1. Loads VAANI with `Audio(decode=False)` and decodes via `soundfile` + `librosa` in `vaani_clean.py`
     (avoids `torchcodec`/FFmpeg ABI crashes on ROCm and `datasets >= 4.x/5.x`).
  2. Strict speaker-disjoint train/val split (`speaker_overlap == 0`), stratified by language & duration.
  3. Filters out transcripts exceeding Whisper's 448-token decoder positional limit before training.
  4. Always decodes validation clips with `language="hi"`, `task="transcribe"`, `max_new_tokens=224`
     (never clips 15s Devanagari sentences like `max_new_tokens=96` did).
  5. Exports `heldout_val_asr_errors.jsonl` (unseen-speaker `(clean_ref, whisper_hyp)` error pairs)
     to feed Phase P2 real-ASR-noise distillation, and pushes model + metrics + errors to HF Hub.

Usage examples:
  # Fast Colab T4 / P0 ROCm dry run (40 clips/lang, 5 steps):
  python3 -m src.asr.train_whisper --mode dryrun --max-clips-per-lang 40 --max-steps 5

  # Full MI300X Phase P1 production run (21.1h VAANI, 3 epochs, auto-push to HF Hub):
  python3 -m src.asr.train_whisper --mode full_bf16 --epochs 3 --batch-size 16 --grad-accum 2 \
      --push-to-hub --hub-repo Ved-iitm/whisper-v3-turbo-marwari-vaani
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import itertools
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.asr.eval_asr import (
    evaluate_asr,
    levenshtein_ops,
    normalize_devanagari,
    script_fidelity_rate,
)
from src.data.vaani_clean import (
    clean_and_filter_vaani_rows,
    speaker_disjoint_split,
    summarize_split,
)

DEFAULT_MODEL_ID = "openai/whisper-large-v3-turbo"
DEFAULT_VAANI_DATASET = "ARTPARK-IISc/Vaani-transcription-part"
DEFAULT_SUBSETS = ("Marwari", "Rajasthani")
WHISPER_MAX_TARGET_POSITIONS = 448
WHISPER_EVAL_MAX_NEW_TOKENS = 224


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def native_bf16_supported() -> bool:
    """
    True only when hardware-native BF16 exists (AMD ROCm MI300X or NVIDIA sm_80+ A100/L4/H100).
    PyTorch's default `is_bf16_supported(including_emulation=True)` returns True on Tesla T4
    (sm_75), which breaks memory-efficient SDPA and forces an O(S^2) FP32 math fallback (~22 GB).
    """
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(getattr(torch.version, "hip", None)) or (
            torch.cuda.get_device_properties(0).major >= 8
        )


class WhisperVAANIDataset(Dataset):
    """
    Lazy Log-Mel PyTorch Dataset over cleaned 16 kHz VAANI clips.

    Why lazy Log-Mel?
    21.1h of 16 kHz float32 audio is ~4.8 GB in RAM, whereas precomputing (128, 3000) float32
    Log-Mel spectrograms for ~10k clips would take ~15.4 GB. Computing Log-Mel on the fly inside
    DataLoader workers keeps memory lean on both laptops/Colab and MI300X.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        processor: Any,
        max_label_tokens: int = WHISPER_MAX_TARGET_POSITIONS,
    ) -> None:
        self.processor = processor
        self.items: List[Dict[str, Any]] = []
        self.dropped_too_long_labels = 0

        for rec in records:
            label_ids = processor.tokenizer(rec["transcript"]).input_ids
            if len(label_ids) > max_label_tokens:
                self.dropped_too_long_labels += 1
                continue
            item = dict(rec)
            item["labels"] = label_ids
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.items[idx]
        feats = self.processor.feature_extractor(
            rec["audio_array"],
            sampling_rate=int(rec.get("sampling_rate", 16_000)),
        ).input_features[0]
        return {
            "input_features": feats,
            "labels": rec["labels"],
            "transcript": rec["transcript"],
            "speaker_id": rec["speaker_id"],
            "speaker_id_status": rec.get("speaker_id_status", "unknown"),
            "reference_image": rec.get("reference_image"),
            "language": rec.get("language", "unknown"),
            "district": rec.get("district", "unknown"),
            "duration": float(rec.get("duration", 0.0)),
        }


@dataclass
class WhisperDataCollator:
    """
    Pads `(B, 128, 3000)` Log-Mel spectrograms and decoder `labels` with `-100` pad masking.
    Strips leading `<|startoftranscript|>` when present across the batch because
    `WhisperForConditionalGeneration` prepends `decoder_start_token_id` internally.
    """

    processor: Any
    bos_token_id: int
    include_metadata: bool = False

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch["attention_mask"].ne(1), -100)

        if labels.shape[1] > 0 and bool((labels[:, 0] == self.bos_token_id).all().item()):
            labels = labels[:, 1:]

        batch["labels"] = labels

        if self.include_metadata:
            batch["transcripts"] = [f["transcript"] for f in features]
            batch["speaker_ids"] = [f["speaker_id"] for f in features]
            batch["speaker_id_statuses"] = [f.get("speaker_id_status", "unknown") for f in features]
            batch["reference_images"] = [f.get("reference_image") for f in features]
            batch["languages"] = [f["language"] for f in features]
            batch["districts"] = [f["district"] for f in features]
            batch["durations"] = [f["duration"] for f in features]

        return batch


def _microbatch_window_size(batch_idx: int, total_batches: int, grad_accum: int) -> int:
    """Return actual number of microbatches in the accumulation window containing `batch_idx` (1-based)."""
    if grad_accum <= 0 or total_batches <= 0 or batch_idx <= 0:
        raise ValueError(
            f"Invalid window args: batch_idx={batch_idx}, total_batches={total_batches}, grad_accum={grad_accum}"
        )
    window_start = ((batch_idx - 1) // grad_accum) * grad_accum
    return min(grad_accum, total_batches - window_start)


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


def tag_error_records(records: Sequence[Dict[str, Any]], partition: str) -> List[Dict[str, Any]]:
    """Attach explicit partition provenance so P2 noise loaders never consume official_test rows."""
    allow_p2 = partition == "validation"
    return [
        {**rec, "partition": partition, "allow_p2_noise": allow_p2}
        for rec in records
    ]


def validate_whisper_args(args: argparse.Namespace) -> None:
    """Reject non-positive training parameters and incompatible flag combinations up front."""
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if args.eval_batch_size <= 0:
        raise ValueError(f"--eval-batch-size must be positive, got {args.eval_batch_size}")
    if args.grad_accum <= 0:
        raise ValueError(f"--grad-accum must be positive, got {args.grad_accum}")
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError(f"--max-steps must be positive, got {args.max_steps}")
    if args.max_clips_per_lang is not None and args.max_clips_per_lang <= 0:
        raise ValueError(f"--max-clips-per-lang must be positive, got {args.max_clips_per_lang}")
    if args.eval_test and (args.source != "vaani" or args.split_policy != "official"):
        raise ValueError(
            "--eval-test requires --source vaani and --split-policy official "
            f"(got source={args.source!r}, split_policy={args.split_policy!r})"
        )


def _load_vaani_partition(
    dataset_id: str,
    subsets: Sequence[str],
    split_name: str,
    max_clips_per_lang: Optional[int],
    token: Any,
    strict_speaker_id: bool = False,
    streaming: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Load and clean one official HF split (`train`, `validation`, or `test`) across subsets.

    Uses non-streaming Parquet loading by default (`streaming=False`), applying HF slice syntax
    `f"{split_name}[:{max_clips_per_lang}]"` when capped so P0 smoke checks exercise the exact
    P1 Parquet path without triggering `datasets 5.2` + `pyarrow 26` streaming shutdown aborts.
    Rows are yielded lazily into `clean_and_filter_vaani_rows` to avoid buffering raw bytes.
    """
    from datasets import Audio, load_dataset

    def _iter_raw_rows() -> Iterable[Dict[str, Any]]:
        for lang in subsets:
            effective_split = (
                f"{split_name}[:{max_clips_per_lang}]"
                if (not streaming and max_clips_per_lang is not None)
                else split_name
            )
            print(
                f"[data] Loading {dataset_id} subset={lang!r} split={effective_split!r} "
                f"(streaming={streaming}, max_clips={max_clips_per_lang})..."
            )
            ds = load_dataset(
                dataset_id,
                lang,
                split=effective_split,
                streaming=streaming,
                token=token,
            ).cast_column("audio", Audio(decode=False))

            if streaming:
                it = iter(ds)
                try:
                    stream_it = (
                        itertools.islice(it, max_clips_per_lang)
                        if max_clips_per_lang is not None
                        else it
                    )
                    for row in stream_it:
                        yield row
                finally:
                    close_fn = getattr(it, "close", None)
                    if callable(close_fn):
                        close_fn()
                    del it
            else:
                for row in ds:
                    yield row
            del ds

    cleaned, stats = clean_and_filter_vaani_rows(
        _iter_raw_rows(),
        min_duration_sec=0.5,
        max_duration_sec=29.5,
        target_sr=16_000,
        strict_speaker_id=strict_speaker_id,
        keep_audio_array=True,
        partition=split_name,
    )
    if streaming:
        gc.collect()
    return cleaned, stats


def load_vaani_splits(
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    val_ratio: float = 0.10,
    seed: int = 42,
    max_clips_per_lang: Optional[int] = None,
    hf_token: Optional[str] = None,
    dataset_id: str = DEFAULT_VAANI_DATASET,
    split_policy: str = "official",
    load_test: bool = False,
    strict_speaker_id: bool = False,
    streaming: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Load VAANI Marwari + Rajasthani with `Audio(decode=False)` and clean transcripts.

    Split policies:
      - `official` (default): uses the publisher's `train` / `validation` (and optional `test`)
        partitions directly, enforcing zero exact basename or decoded-audio-hash overlap across
        all partition pairs (`train`/`val`, `train`/`test`, `val`/`test`) and keeping
        `speaker_disjoint_verified=False` until full-VAANI `speakerID` provenance is verified.
      - `speaker_disjoint`: splits `train` via `speaker_disjoint_split`.
    """
    token = hf_token or os.environ.get("HF_TOKEN") or True
    test_records: List[Dict[str, Any]] = []

    if split_policy == "official":
        train_records, train_filter = _load_vaani_partition(
            dataset_id=dataset_id,
            subsets=subsets,
            split_name="train",
            max_clips_per_lang=max_clips_per_lang,
            token=token,
            strict_speaker_id=strict_speaker_id,
            streaming=streaming,
        )
        val_cap = (
            min(max_clips_per_lang, max(4, int(max_clips_per_lang * 0.5)))
            if max_clips_per_lang is not None
            else None
        )
        val_records, val_filter = _load_vaani_partition(
            dataset_id=dataset_id,
            subsets=subsets,
            split_name="validation",
            max_clips_per_lang=val_cap,
            token=token,
            strict_speaker_id=strict_speaker_id,
            streaming=streaming,
        )
        filter_stats: Dict[str, Any] = {"train": train_filter, "validation": val_filter}

        summary = summarize_split(train_records, val_records, split_policy="official")
        if summary["audio_basename_overlap"] != 0 or summary["audio_hash_overlap"] != 0:
            raise RuntimeError(
                "FATAL: exact audio overlap between train and validation: "
                f"basename={summary['audio_basename_overlap']}, hash={summary['audio_hash_overlap']}"
            )

        if load_test:
            test_records, test_filter = _load_vaani_partition(
                dataset_id=dataset_id,
                subsets=subsets,
                split_name="test",
                max_clips_per_lang=val_cap,
                token=token,
                strict_speaker_id=strict_speaker_id,
                streaming=streaming,
            )
            filter_stats["test"] = test_filter
            test_summary = summarize_split(train_records, test_records, split_policy="official_test")
            if test_summary["audio_basename_overlap"] != 0 or test_summary["audio_hash_overlap"] != 0:
                raise RuntimeError(
                    "FATAL: exact audio overlap between train and test: "
                    f"basename={test_summary['audio_basename_overlap']}, "
                    f"hash={test_summary['audio_hash_overlap']}"
                )
            val_test_summary = summarize_split(
                val_records, test_records, split_policy="official_val_vs_test"
            )
            if (
                val_test_summary["audio_basename_overlap"] != 0
                or val_test_summary["audio_hash_overlap"] != 0
            ):
                raise RuntimeError(
                    "FATAL: exact audio overlap between validation and test: "
                    f"basename={val_test_summary['audio_basename_overlap']}, "
                    f"hash={val_test_summary['audio_hash_overlap']}"
                )
            summary["test_partition"] = {
                "clips": test_summary["val_clips"],
                "hours": test_summary["val_hours"],
                "languages": test_summary["val_languages"],
                "district_counts": test_summary["val_district_counts"],
                "parsed_speaker_overlap_with_train": test_summary["parsed_speaker_overlap"],
                "parsed_speaker_overlap_with_val": val_test_summary["parsed_speaker_overlap"],
                "unresolved_speaker_clips": test_summary["val_unresolved_speaker_clips"],
                "parsed_candidate_ids_disjoint": bool(
                    test_summary["parsed_candidate_ids_disjoint"]
                    and val_test_summary["parsed_candidate_ids_disjoint"]
                ),
                "speaker_disjoint_verified": False,
                "val_test_basename_overlap": val_test_summary["audio_basename_overlap"],
                "val_test_audio_hash_overlap": val_test_summary["audio_hash_overlap"],
                "reference_image_overlap_with_train_distinct": test_summary["reference_image_overlap_distinct"],
                "clips_with_seen_reference_image": test_summary["val_clips_with_seen_reference_image"],
            }
            if not summary["test_partition"]["speaker_disjoint_verified"]:
                summary["speaker_disjoint_verified"] = False

        summary["filter_stats"] = filter_stats
        if not summary["speaker_disjoint_verified"]:
            print(
                f"[data] Note: Official VAANI splits loaded. Speaker separation is UNVERIFIED "
                f"(unresolved fallback clips: train={summary['train_unresolved_speaker_clips']}, "
                f"val={summary['val_unresolved_speaker_clips']}; parsed candidate overlap="
                f"{summary['parsed_speaker_overlap']}; seen val referenceImage clips="
                f"{summary['val_clips_with_seen_reference_image']})."
            )
        print(f"[data] Official split summary: {json.dumps(summary, ensure_ascii=False)}")
        return train_records, val_records, test_records, summary

    if split_policy == "speaker_disjoint":
        cleaned, filter_stats = _load_vaani_partition(
            dataset_id=dataset_id,
            subsets=subsets,
            split_name="train",
            max_clips_per_lang=max_clips_per_lang,
            token=token,
            strict_speaker_id=strict_speaker_id,
            streaming=streaming,
        )
        print(f"[data] Filter stats: {filter_stats}")
        train_records, val_records = speaker_disjoint_split(
            cleaned,
            val_ratio=val_ratio,
            seed=seed,
            speaker_key="speaker_id",
            stratify_key="language",
            weight_key="duration",
        )
        summary = summarize_split(train_records, val_records, split_policy="speaker_disjoint")
        summary["filter_stats"] = filter_stats
        if summary["speaker_overlap"] != 0:
            raise RuntimeError(f"FATAL: speaker overlap detected: {summary['speaker_overlap']}")
        if not summary["speaker_disjoint_verified"]:
            print(
                "[data][WARN] speaker_disjoint_split ran without verified full-VAANI speaker IDs "
                f"(unresolved: train={summary['train_unresolved_speaker_clips']}, "
                f"val={summary['val_unresolved_speaker_clips']}). "
                "Do NOT claim unseen-speaker generalization without verified speaker IDs."
            )
        print(f"[data] Split summary: {json.dumps(summary, ensure_ascii=False)}")
        return train_records, val_records, test_records, summary

    raise ValueError(f"Unknown split_policy={split_policy!r}; expected 'official' or 'speaker_disjoint'")


def build_synthetic_splits(
    num_speakers_per_lang: int = 4,
    clips_per_speaker: int = 3,
    val_ratio: float = 0.25,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Generate tiny deterministic Devanagari audio rows for offline CPU / CI dry runs."""
    rng = np.random.default_rng(seed)
    sample_texts = [
        "आज नागौर मंडी में जीरा रो भाव कांई चाल रह्यो है।",
        "काले सवेरे जोधपुर जिला में मेह आवेलो कांई।",
        "मेड़ता मंडी में ईसबगोल कतरो रुपया क्विंटल बिक रह्यो है।",
        "जीरा री फसल में चरमा रोग लाग गयो है कांई उपाय करूं।",
    ]
    rows: List[Dict[str, Any]] = []
    idx = 0
    for lang in DEFAULT_SUBSETS:
        for s in range(num_speakers_per_lang):
            spk_num = 110000 + (0 if lang == "Marwari" else 500) + s
            for c in range(clips_per_speaker):
                wav = (0.02 * rng.standard_normal(16_000)).astype(np.float32)
                rows.append(
                    {
                        "audio": {
                            "array": wav,
                            "sampling_rate": 16_000,
                            "path": f"IISc_VaaniProject_S_Rajasthan_Nagaur_{spk_num}_{1000 + idx}_x.wav",
                        },
                        "language": lang,
                        "district": "Nagaur",
                        "gender": "Male" if s % 2 == 0 else "Female",
                        "transcript": sample_texts[(idx + c) % len(sample_texts)],
                    }
                )
                idx += 1

    cleaned, filter_stats = clean_and_filter_vaani_rows(rows, target_sr=16_000)
    train_records, val_records = speaker_disjoint_split(
        cleaned, val_ratio=val_ratio, seed=seed, stratify_key="language", weight_key="duration"
    )
    summary = summarize_split(train_records, val_records)
    summary["filter_stats"] = filter_stats
    return train_records, val_records, summary


def configure_whisper_generation(model: Any) -> None:
    """
    Prevent `max_length` vs `max_new_tokens` conflict warnings while keeping
    Whisper forced to Hindi/Devanagari transcribe without timestamps.
    """
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        if hasattr(gen_cfg, "max_length"):
            gen_cfg.max_length = None
        if hasattr(gen_cfg, "forced_decoder_ids"):
            gen_cfg.forced_decoder_ids = None


def build_whisper_model(
    model_id: str,
    mode: str,
    device: str,
    lora_r: int = 16,
    lora_alpha: int = 32,
    grad_checkpointing: bool = False,
) -> Tuple[Any, Optional[torch.dtype], bool]:
    """
    Load Whisper model and return `(model, autocast_dtype, use_grad_scaler)`.

    Precision rules (Zero Black Boxes):
      - `full_bf16` on GPU (MI300X / A100): keep FP32 master weights (~3.2 GB for 809M params)
        and run forward/backward inside `torch.amp.autocast(dtype=torch.bfloat16)` so `lr=1e-5`
        updates never suffer BF16 mantissa rounding stagnation. No GradScaler needed for BF16.
      - `dryrun` on GPU (Colab T4 / MI300X): LoRA adapter (`r=16, alpha=32`, ~0.8% trainable)
        with BF16 autocast when supported, else FP16 autocast + GradScaler.
      - CPU fallback: pure FP32, no autocast, no GradScaler.
    """
    from transformers import AutoModelForSpeechSeq2Seq

    use_cuda = device.startswith("cuda")
    bf16_ok = use_cuda and native_bf16_supported()

    if mode == "full_bf16":
        autocast_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else None)
        use_grad_scaler = autocast_dtype == torch.float16
        model = _load_pretrained_with_dtype(AutoModelForSpeechSeq2Seq, model_id, torch.float32)
    elif mode == "dryrun":
        autocast_dtype = (
            torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else None)
        )
        use_grad_scaler = autocast_dtype == torch.float16
        load_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else torch.float32)
        model = _load_pretrained_with_dtype(AutoModelForSpeechSeq2Seq, model_id, load_dtype)
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'dryrun' or 'full_bf16'")

    model.config.use_cache = False
    configure_whisper_generation(model)

    if grad_checkpointing:
        model.gradient_checkpointing_enable()

    if mode == "dryrun":
        from peft import LoraConfig, get_peft_model

        if grad_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            lora_dropout=0.05,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        # Keep trainable LoRA weights in FP32 so FP16 GradScaler.unscale_() on Colab T4
        # never fails with "Attempting to unscale FP16 gradients" and BF16 updates stay exact.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
        model.print_trainable_parameters()

    model.to(device)
    return model, autocast_dtype, use_grad_scaler


def _autocast_ctx(device: str, autocast_dtype: Optional[torch.dtype]):
    if autocast_dtype is None or not device.startswith("cuda"):
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)


def _compute_grouped_metrics(error_records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute Layer-1 ASR metrics stratified by language, district, and seen referenceImage."""
    def _score_groups(buckets: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key in sorted(buckets.keys()):
            recs = buckets[key]
            m = evaluate_asr([r["clean_ref"] for r in recs], [r["whisper_hyp"] for r in recs])
            m["num_clips"] = len(recs)
            out[key] = m
        return out

    by_lang: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_dist: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_lang_dist: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_ref_seen: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in error_records:
        lang = str(rec.get("language", "unknown"))
        dist = str(rec.get("district", "unknown"))
        by_lang[lang].append(rec)
        by_dist[dist].append(rec)
        by_lang_dist[f"{lang}/{dist}"].append(rec)
        seen = rec.get("seen_in_train_image")
        if seen is True:
            by_ref_seen["seen_in_train"].append(rec)
        elif seen is False:
            by_ref_seen["unseen_in_train"].append(rec)

    return {
        "by_language": _score_groups(by_lang),
        "by_district": _score_groups(by_dist),
        "by_language_district": _score_groups(by_lang_dist),
        "by_reference_image_seen": _score_groups(by_ref_seen),
    }


def _select_validation_wer(
    val_metrics: Dict[str, Any],
    select_metric_language: Optional[str] = "Marwari",
    strict: bool = False,
) -> Tuple[float, str]:
    """
    Pick the checkpoint-selection WER. Prefer target dialect (`Marwari`) when present in
    validation so auxiliary `Rajasthani` clips cannot mask Marwari regression.
    """
    by_lang = val_metrics.get("by_language") or {}
    if select_metric_language and select_metric_language != "all":
        if select_metric_language in by_lang:
            return float(by_lang[select_metric_language]["wer"]), f"val_wer:{select_metric_language}"
        if strict:
            raise ValueError(
                f"Required validation language {select_metric_language!r} missing from "
                f"by_language={sorted(by_lang.keys())}"
            )
    return float(val_metrics["wer"]), "val_wer:all"


def _format_language_summary(metrics: Dict[str, Any]) -> str:
    by_lang = metrics.get("by_language") or {}
    parts = [
        f"{lang}={m['wer']:.4f} ({m['num_clips']})"
        for lang, m in sorted(by_lang.items())
    ]
    return " | ".join(parts)


@torch.no_grad()
def evaluate_whisper(
    model: Any,
    processor: Any,
    val_loader: DataLoader,
    device: str,
    autocast_dtype: Optional[torch.dtype] = None,
    max_new_tokens: int = WHISPER_EVAL_MAX_NEW_TOKENS,
    language: str = "hi",
    task: str = "transcribe",
    max_eval_batches: Optional[int] = None,
    train_reference_images: Optional[Set[str]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Evaluate Whisper on an eval DataLoader with `max_new_tokens=224`, returning:
      1. Corpus-level Layer-1 metrics (`wer`, `cer`, `sfr`, `subs`, `dels`, `ins`, `ref_words`,
         `num_clips`) plus `by_language`, `by_district`, `by_language_district`, and
         `by_reference_image_seen` breakdowns.
      2. Per-clip held-out real-ASR error records for Phase P2 noise-distribution distillation.
    """
    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", False)
    model.eval()
    model.config.use_cache = True

    refs: List[str] = []
    hyps: List[str] = []
    error_records: List[Dict[str, Any]] = []
    num_truncated_hyps = 0

    model_dtype = next(model.parameters()).dtype
    eos_id = getattr(processor.tokenizer, "eos_token_id", None)
    pad_id = getattr(processor.tokenizer, "pad_token_id", eos_id)

    for b_idx, batch in enumerate(val_loader):
        if max_eval_batches is not None and b_idx >= max_eval_batches:
            break
        feats = batch["input_features"].to(device=device, dtype=model_dtype)
        with _autocast_ctx(device, autocast_dtype):
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
            }
            # Tiny unit-test configs without Whisper multilingual tokenizer metadata skip language/task
            if getattr(processor.tokenizer, "prefix_tokens", None) is not None:
                gen_kwargs["language"] = language
                gen_kwargs["task"] = task
            pred_ids = model.generate(feats, **gen_kwargs)

        decoded = processor.batch_decode(
            pred_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        ref_images = batch.get("reference_images") or [None] * len(decoded)
        spk_statuses = batch.get("speaker_id_statuses") or ["unknown"] * len(decoded)

        for i, hyp_raw in enumerate(decoded):
            seq_ids = pred_ids[i].tolist() if hasattr(pred_ids[i], "tolist") else list(pred_ids[i])
            if pad_id is not None:
                while seq_ids and seq_ids[-1] == pad_id and pad_id != eos_id:
                    seq_ids.pop()
            hit_token_cap = bool(
                len(seq_ids) >= max_new_tokens
                and (eos_id is None or (seq_ids and seq_ids[-1] != eos_id))
            )
            if hit_token_cap:
                num_truncated_hyps += 1
            ref_raw = batch["transcripts"][i]
            hyp_clean = hyp_raw.strip()
            refs.append(ref_raw)
            hyps.append(hyp_clean)

            r_norm = normalize_devanagari(ref_raw)
            h_norm = normalize_devanagari(hyp_clean)
            w_edits, subs, dels, ins = levenshtein_ops(r_norm.split(), h_norm.split())
            rc, hc = list(r_norm.replace(" ", "")), list(h_norm.replace(" ", ""))
            c_edits, _, _, _ = levenshtein_ops(rc, hc)

            ref_img = ref_images[i]
            seen_in_train: Optional[bool] = None
            if train_reference_images is not None and ref_img:
                seen_in_train = str(ref_img) in train_reference_images

            error_records.append(
                {
                    "speaker_id": batch["speaker_ids"][i],
                    "speaker_id_status": spk_statuses[i],
                    "reference_image": ref_img,
                    "seen_in_train_image": seen_in_train,
                    "language": batch["languages"][i],
                    "district": batch["districts"][i],
                    "duration": round(float(batch["durations"][i]), 3),
                    "clean_ref": ref_raw,
                    "whisper_hyp": hyp_clean,
                    "word_edits": w_edits,
                    "subs": subs,
                    "dels": dels,
                    "ins": ins,
                    "ref_words": len(r_norm.split()),
                    "cer": round(c_edits / max(1, len(rc)), 4),
                    "sfr": round(script_fidelity_rate(hyp_clean), 4),
                }
            )

    metrics = evaluate_asr(refs, hyps)
    metrics["num_clips"] = len(refs)
    metrics["num_truncated_hyps"] = num_truncated_hyps
    metrics.update(_compute_grouped_metrics(error_records))

    model.config.use_cache = prev_use_cache
    if was_training:
        model.train()

    return metrics, error_records


def _reload_best_model_for_eval(
    best_dir: Path,
    model_id: str,
    mode: str,
    device: str,
    autocast_dtype: Optional[torch.dtype],
) -> Any:
    """Reload the saved best validation checkpoint for final untouched test evaluation."""
    from transformers import AutoModelForSpeechSeq2Seq

    use_cuda = device.startswith("cuda")
    if mode == "dryrun":
        from peft import PeftModel

        load_dtype = autocast_dtype if (use_cuda and autocast_dtype is not None) else torch.float32
        base = _load_pretrained_with_dtype(AutoModelForSpeechSeq2Seq, model_id, load_dtype)
        configure_whisper_generation(base)
        reloaded = PeftModel.from_pretrained(base, str(best_dir))
    else:
        reloaded = _load_pretrained_with_dtype(AutoModelForSpeechSeq2Seq, str(best_dir), torch.float32)
        configure_whisper_generation(reloaded)

    reloaded.to(device)
    reloaded.eval()
    return reloaded


def write_jsonl(records: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")


def _atomic_save_dir(target_dir: Path, writer_fn: Any) -> None:
    """
    Save into a fresh sibling staging directory first, then atomically swap into `target_dir`.
    If writing fails (for example disk full), the previous valid checkpoint at `target_dir` remains intact.
    """
    staging_dir = target_dir.parent / f".{target_dir.name}.staging_{os.getpid()}"
    backup_dir = target_dir.parent / f".{target_dir.name}.backup_{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        writer_fn(staging_dir)
        if not any(staging_dir.iterdir()):
            raise RuntimeError(f"Staging checkpoint directory is empty after save: {staging_dir}")
        if target_dir.exists():
            target_dir.rename(backup_dir)
        staging_dir.rename(target_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
    except Exception:
        if not target_dir.exists() and backup_dir.exists():
            backup_dir.rename(target_dir)
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise


def _assert_hub_repo_privacy(
    api: Any,
    hub_repo: str,
    private: bool,
    must_exist: bool = False,
) -> bool:
    """
    Verify repository existence and privacy on HF Hub without failing open.
    - When `must_exist=False`: returns False ONLY on RepositoryNotFoundError.
    - When `must_exist=True`: raises RuntimeError if repo cannot be affirmatively confirmed.
    - When `private=True`: raises RuntimeError unless `info.private is True`.
    """
    try:
        info = api.repo_info(repo_id=hub_repo, repo_type="model")
    except Exception as exc:
        if not must_exist and exc.__class__.__name__ == "RepositoryNotFoundError":
            return False
        if must_exist:
            raise RuntimeError(
                f"Could not affirmatively confirm private={private} visibility for {hub_repo!r}: {exc}"
            ) from exc
        raise
    if private and getattr(info, "private", False) is not True:
        raise RuntimeError(
            f"Refusing to upload private artifacts to existing public repo {hub_repo!r}. "
            "Pass --public-hub only if you explicitly intend public release."
        )
    return True


def verify_hub_write_access(
    hub_repo: str,
    private: bool = True,
    api: Any = None,
) -> Dict[str, Any]:
    """
    Prove real Hugging Face write permission and private visibility BEFORE training starts.
    Uploads a tiny probe file and verifies it appears in remote repo files.
    """
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()

    existed = _assert_hub_repo_privacy(api, hub_repo, private=private, must_exist=False)
    if not existed:
        api.create_repo(repo_id=hub_repo, repo_type="model", private=private, exist_ok=True)
    _assert_hub_repo_privacy(api, hub_repo, private=private, must_exist=True)

    probe_bytes = json.dumps(
        {"probe": "pre_train_write_check", "ts": int(time.time()), "private": private},
        allow_nan=False,
    ).encode("utf-8")
    probe_path = "artifacts/_write_probe.json"
    api.upload_file(
        path_or_fileobj=probe_bytes,
        path_in_repo=probe_path,
        repo_id=hub_repo,
        repo_type="model",
        commit_message="Pre-training Hugging Face write-access probe",
    )
    remote_files = set(api.list_repo_files(repo_id=hub_repo, repo_type="model"))
    if probe_path not in remote_files:
        raise RuntimeError(
            f"Hugging Face write probe remote verification failed: {probe_path!r} not in {hub_repo!r}"
        )
    print(f"✓ Verified HF Hub write access (private={private}) -> https://huggingface.co/{hub_repo}")
    return {"hub_repo": hub_repo, "private": private, "probe_path": probe_path}


def push_artifacts_to_hub(
    best_checkpoint_dir: Path,
    artifact_files: Sequence[Path],
    hub_repo: str,
    private: bool = True,
    api: Any = None,
    verify_remote: bool = True,
) -> None:
    """Push best model/processor + required artifacts to HF Hub and verify every uploaded file remotely."""
    if not best_checkpoint_dir.exists() or not any(best_checkpoint_dir.iterdir()):
        raise FileNotFoundError(f"Checkpoint directory is missing or empty: {best_checkpoint_dir}")
    local_ckpt_rel = sorted(
        p.relative_to(best_checkpoint_dir).as_posix()
        for p in best_checkpoint_dir.rglob("*")
        if p.is_file()
    )
    has_local_weights = any(f.endswith((".safetensors", ".bin")) for f in local_ckpt_rel)
    has_local_cfg = ("config.json" in local_ckpt_rel) or ("adapter_config.json" in local_ckpt_rel)
    if not has_local_cfg or not has_local_weights:
        raise FileNotFoundError(
            f"Checkpoint directory {best_checkpoint_dir} is incomplete "
            f"(has_config={has_local_cfg}, has_weights={has_local_weights}, files={local_ckpt_rel})"
        )

    missing_local = [str(p) for p in artifact_files if not p.exists()]
    if missing_local:
        raise FileNotFoundError(f"Missing required artifact file(s) before Hub upload: {missing_local}")

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()

    existed = _assert_hub_repo_privacy(api, hub_repo, private=private, must_exist=False)
    if not existed:
        api.create_repo(repo_id=hub_repo, repo_type="model", private=private, exist_ok=True)
    _assert_hub_repo_privacy(api, hub_repo, private=private, must_exist=True)

    api.upload_folder(
        folder_path=str(best_checkpoint_dir),
        repo_id=hub_repo,
        repo_type="model",
        commit_message="Upload best Whisper checkpoint & processor",
    )
    expected_remote = list(local_ckpt_rel)
    for fpath in artifact_files:
        remote_name = f"artifacts/{fpath.name}"
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=remote_name,
            repo_id=hub_repo,
            repo_type="model",
            commit_message=f"Upload {fpath.name}",
        )
        expected_remote.append(remote_name)

    if verify_remote:
        remote_files = set(api.list_repo_files(repo_id=hub_repo, repo_type="model"))
        missing_remote = [name for name in expected_remote if name not in remote_files]
        if missing_remote:
            raise RuntimeError(
                f"HF Hub remote verification failed for {hub_repo!r}: missing={missing_remote}"
            )

    print(f"✓ Pushed & verified checkpoint + artifacts -> https://huggingface.co/{hub_repo}")


def train_whisper(args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoProcessor, get_cosine_schedule_with_warmup

    validate_whisper_args(args)
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best_checkpoint"

    if args.push_to_hub and not args.data_audit_only:
        verify_hub_write_access(args.hub_repo, private=not args.public_hub)

    test_recs: List[Dict[str, Any]] = []
    if args.source == "synthetic":
        train_recs, val_recs, split_summary = build_synthetic_splits(
            val_ratio=0.25, seed=args.seed
        )
    else:
        max_clips = args.max_clips_per_lang
        if args.mode == "dryrun" and max_clips is None and not args.data_audit_only:
            max_clips = 40
        train_recs, val_recs, test_recs, split_summary = load_vaani_splits(
            subsets=tuple(args.subsets),
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_clips_per_lang=max_clips,
            split_policy=args.split_policy,
            load_test=args.eval_test and args.split_policy == "official",
            strict_speaker_id=args.strict_speaker_id,
            streaming=args.streaming,
        )

    split_path = out_dir / "split_summary.json"
    if args.data_audit_only:
        split_path.write_text(
            json.dumps(split_summary, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        print(f"✓ Data audit complete (no model loaded) -> {split_path}")
        return split_summary

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[env] mode={args.mode} | device={device} | model={args.model_id} | "
        f"native_bf16={native_bf16_supported()}"
    )
    if device.startswith("cuda"):
        props = torch.cuda.get_device_properties(0)
        print(f"[env] GPU={props.name} | total_VRAM={props.total_memory / 1e9:.1f} GB")

    processor = AutoProcessor.from_pretrained(args.model_id, language="hi", task="transcribe")
    bos_id = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")

    train_ds = WhisperVAANIDataset(train_recs, processor)
    val_ds = WhisperVAANIDataset(val_recs, processor)
    test_ds = WhisperVAANIDataset(test_recs, processor) if test_recs else None
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Retained train/val splits must be non-empty (got train={len(train_ds)}, val={len(val_ds)})"
        )
    if args.eval_test and (test_ds is None or len(test_ds) == 0):
        raise ValueError("--eval-test was requested, but 0 official test clips survived filtering.")

    # Derive train referenceImage membership strictly from post-filter training items
    train_ref_images: Set[str] = {
        str(r["reference_image"]) for r in train_ds.items if r.get("reference_image")
    }

    split_summary["dropped_labels_gt_448"] = {
        "train": train_ds.dropped_too_long_labels,
        "val": val_ds.dropped_too_long_labels,
        "test": test_ds.dropped_too_long_labels if test_ds is not None else 0,
    }
    split_summary["retained_after_label_filter"] = {
        "train": len(train_ds),
        "val": len(val_ds),
        "test": len(test_ds) if test_ds is not None else 0,
    }
    split_path = out_dir / "split_summary.json"
    split_path.write_text(
        json.dumps(split_summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"[data] Ready: train={len(train_ds)}, val={len(val_ds)}, "
        f"test={len(test_ds) if test_ds is not None else 0} "
        f"(dropped >448 label tokens: train={train_ds.dropped_too_long_labels}, "
        f"val={val_ds.dropped_too_long_labels})"
    )

    train_collator = WhisperDataCollator(processor=processor, bos_token_id=bos_id, include_metadata=False)
    eval_collator = WhisperDataCollator(processor=processor, bos_token_id=bos_id, include_metadata=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
        collate_fn=train_collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
        collate_fn=eval_collator,
    )

    model, autocast_dtype, use_grad_scaler = build_whisper_model(
        model_id=args.model_id,
        mode=args.mode,
        device=device,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        grad_checkpointing=args.grad_checkpointing,
    )

    lr = args.lr if args.lr is not None else (1e-4 if args.mode == "dryrun" else 1e-5)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    if args.epochs is not None:
        epochs = args.epochs
    elif args.max_steps is not None:
        epochs = max(1, math.ceil(args.max_steps / steps_per_epoch))
    else:
        epochs = 1 if args.mode == "dryrun" else 3
    total_opt_steps = args.max_steps if args.max_steps is not None else steps_per_epoch * epochs
    warmup_steps = int(total_opt_steps * args.warmup_ratio) if total_opt_steps >= 10 else 0

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_opt_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    strict_lang_select = bool(
        args.source == "vaani"
        and args.select_metric_language
        and args.select_metric_language != "all"
        and args.select_metric_language in args.subsets
        and args.max_eval_batches is None
    )

    history: List[Dict[str, Any]] = []
    baseline_val_wer: Optional[float] = None
    best_wer = float("inf")
    best_epoch = 0
    saved_this_run = False
    selection_metric_name = "val_wer:all"
    best_errors: List[Dict[str, Any]] = []
    max_eval_batches = args.max_eval_batches

    # Epoch 0: Zero-shot baseline on exact same validation partition
    if not args.skip_baseline_eval:
        print("\n=== Epoch 0: Zero-Shot Baseline Evaluation ===")
        base_metrics, base_errors = evaluate_whisper(
            model=model,
            processor=processor,
            val_loader=val_loader,
            device=device,
            autocast_dtype=autocast_dtype,
            max_new_tokens=args.max_new_tokens,
            max_eval_batches=max_eval_batches,
            train_reference_images=train_ref_images or None,
        )
        base_sel_wer, selection_metric_name = _select_validation_wer(
            base_metrics, args.select_metric_language, strict=strict_lang_select
        )
        if not math.isfinite(base_sel_wer):
            raise RuntimeError(f"Non-finite baseline validation WER: {base_sel_wer}")
        lang_str = _format_language_summary(base_metrics)
        print(
            f"[eval epoch=0] WER={base_metrics['wer']:.4f} ({lang_str}) | "
            f"CER={base_metrics['cer']:.4f} | SFR={base_metrics['sfr']:.4f} | "
            f"clips={base_metrics['num_clips']} | truncated={base_metrics['num_truncated_hyps']}"
        )
        history.append({"epoch": 0, "train_loss": None, "val": base_metrics})
        baseline_val_wer = base_sel_wer
        best_errors = base_errors

    global_opt_step = 0
    consecutive_skips = 0
    model_dtype = next(model.parameters()).dtype
    t_start = time.time()
    errors_path = out_dir / "heldout_val_asr_errors.jsonl"
    metrics_path = out_dir / "eval_metrics.json"

    for epoch in range(1, epochs + 1):
        model.train()
        model.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        micro_steps = 0
        total_batches = len(train_loader)

        print(f"\n=== Epoch {epoch}/{epochs} (lr={lr}, grad_accum={args.grad_accum}) ===")
        for batch_idx, batch in enumerate(train_loader, start=1):
            feats = batch["input_features"].to(device=device, dtype=model_dtype, non_blocking=True)
            labels = batch["labels"].to(device=device, non_blocking=True)

            window_size = _microbatch_window_size(batch_idx, total_batches, args.grad_accum)
            with _autocast_ctx(device, autocast_dtype):
                out = model(input_features=feats, labels=labels)
                raw_loss = out.loss
                if not torch.isfinite(raw_loss):
                    raise RuntimeError(f"Non-finite Whisper training loss at epoch={epoch}, batch={batch_idx}: {raw_loss}")
                loss = raw_loss / window_size

            if use_grad_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(raw_loss.item())
            micro_steps += 1

            is_update_step = (batch_idx % args.grad_accum == 0) or (batch_idx == total_batches)
            if is_update_step:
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
                        if device.startswith("cuda")
                        else ""
                    )
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"  step {global_opt_step}/{total_opt_steps} | "
                        f"loss={running_loss / micro_steps:.4f} | lr={cur_lr:.2e}{mem_str}"
                    )

                if args.max_steps is not None and global_opt_step >= args.max_steps:
                    break

        avg_train_loss = running_loss / max(1, micro_steps)
        val_metrics, val_errors = evaluate_whisper(
            model=model,
            processor=processor,
            val_loader=val_loader,
            device=device,
            autocast_dtype=autocast_dtype,
            max_new_tokens=args.max_new_tokens,
            max_eval_batches=max_eval_batches,
            train_reference_images=train_ref_images or None,
        )
        val_sel_wer, selection_metric_name = _select_validation_wer(
            val_metrics, args.select_metric_language, strict=strict_lang_select
        )
        if not math.isfinite(val_sel_wer):
            raise RuntimeError(f"Non-finite validation WER at epoch={epoch}: {val_sel_wer}")
        lang_str = _format_language_summary(val_metrics)
        print(
            f"[eval epoch={epoch}] train_loss={avg_train_loss:.4f} | "
            f"WER={val_metrics['wer']:.4f} ({lang_str}) | CER={val_metrics['cer']:.4f} | "
            f"SFR={val_metrics['sfr']:.4f} | truncated={val_metrics['num_truncated_hyps']} | "
            f"elapsed={(time.time() - t_start) / 60:.1f}m"
        )
        for sample in val_errors[:3]:
            print(f"  REF: {sample['clean_ref']}")
            print(f"  HYP: {sample['whisper_hyp']}")

        history.append({"epoch": epoch, "train_loss": round(avg_train_loss, 5), "val": val_metrics})

        # Save whenever a trained epoch improves validation selection WER (atomic swap, requires >=1 optimizer update)
        if global_opt_step > 0 and ((not saved_this_run) or val_sel_wer <= best_wer):
            best_wer = val_sel_wer
            best_epoch = epoch
            best_errors = val_errors

            def _write_ckpt(staging_dir: Path) -> None:
                model.save_pretrained(staging_dir)
                processor.save_pretrained(staging_dir)

            _atomic_save_dir(best_dir, _write_ckpt)
            saved_this_run = True
            print(
                f"  ✓ Saved best checkpoint -> {best_dir} "
                f"({selection_metric_name}={val_sel_wer:.4f}, overall_val_wer={val_metrics['wer']:.4f})"
            )
            if args.push_to_hub and args.push_every_epoch:
                write_jsonl(tag_error_records(best_errors, partition="validation"), errors_path)
                interim_payload = {
                    "model_id": args.model_id,
                    "mode": args.mode,
                    "actual_autocast_dtype": str(autocast_dtype) if autocast_dtype else "fp32",
                    "split_policy": args.split_policy if args.source == "vaani" else "synthetic_speaker_disjoint",
                    "selection_metric": selection_metric_name,
                    "best_epoch": best_epoch,
                    "lr": lr,
                    "epochs_completed": len([h for h in history if h["epoch"] > 0]),
                    "global_opt_steps": global_opt_step,
                    "baseline_val_wer": round(baseline_val_wer, 5) if baseline_val_wer is not None else None,
                    "best_val_wer": round(best_wer, 5),
                    "improved_over_baseline": (
                        bool(best_wer < baseline_val_wer) if baseline_val_wer is not None else None
                    ),
                    "eval_is_partial": max_eval_batches is not None,
                    "max_new_tokens": args.max_new_tokens,
                    "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
                    "history": history,
                    "official_test": None,
                }
                metrics_path.write_text(
                    json.dumps(interim_payload, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8",
                )
                push_artifacts_to_hub(
                    best_checkpoint_dir=best_dir,
                    artifact_files=[metrics_path, split_path, errors_path],
                    hub_repo=args.hub_repo,
                    private=not args.public_hub,
                )

        if args.max_steps is not None and global_opt_step >= args.max_steps:
            break

    if global_opt_step == 0 or not saved_this_run:
        raise RuntimeError(
            f"Training completed without valid parameter updates or saved checkpoint "
            f"(global_opt_steps={global_opt_step}, saved_this_run={saved_this_run})."
        )
    if args.max_steps is not None and global_opt_step < args.max_steps:
        raise RuntimeError(
            f"Requested --max-steps {args.max_steps} but completed only {global_opt_step} optimizer updates."
        )

    write_jsonl(tag_error_records(best_errors, partition="validation"), errors_path)

    test_metrics: Optional[Dict[str, Any]] = None
    test_errors_path: Optional[Path] = None
    if test_ds is not None and len(test_ds) > 0:
        print("\n=== Final One-Shot Official Test Evaluation (Reloaded Best Val Checkpoint) ===")
        # Always reload serialized checkpoint + processor to verify save/load parity before upload
        eval_processor = AutoProcessor.from_pretrained(str(best_dir), language="hi", task="transcribe")
        eval_model = _reload_best_model_for_eval(
            best_dir=best_dir,
            model_id=args.model_id,
            mode=args.mode,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.startswith("cuda"),
            collate_fn=WhisperDataCollator(processor=eval_processor, bos_token_id=bos_id, include_metadata=True),
        )
        test_metrics, test_errors = evaluate_whisper(
            model=eval_model,
            processor=eval_processor,
            val_loader=test_loader,
            device=device,
            autocast_dtype=autocast_dtype,
            max_new_tokens=args.max_new_tokens,
            max_eval_batches=max_eval_batches,
            train_reference_images=train_ref_images or None,
        )
        test_errors_path = out_dir / "official_test_asr_errors.jsonl"
        write_jsonl(tag_error_records(test_errors, partition="official_test"), test_errors_path)
        t_lang_str = _format_language_summary(test_metrics)
        print(
            f"[eval official_test] WER={test_metrics['wer']:.4f} ({t_lang_str}) | "
            f"CER={test_metrics['cer']:.4f} | SFR={test_metrics['sfr']:.4f} | "
            f"clips={test_metrics['num_clips']} | truncated={test_metrics['num_truncated_hyps']}"
        )
        for ld, m in sorted((test_metrics.get("by_language_district") or {}).items()):
            print(f"  [test {ld}] WER={m['wer']:.4f} | CER={m['cer']:.4f} | clips={m['num_clips']}")

    metrics_payload = {
        "model_id": args.model_id,
        "mode": args.mode,
        "actual_autocast_dtype": str(autocast_dtype) if autocast_dtype else "fp32",
        "split_policy": args.split_policy if args.source == "vaani" else "synthetic_speaker_disjoint",
        "selection_metric": selection_metric_name,
        "best_epoch": best_epoch,
        "lr": lr,
        "epochs_completed": len([h for h in history if h["epoch"] > 0]),
        "global_opt_steps": global_opt_step,
        "baseline_val_wer": round(baseline_val_wer, 5) if baseline_val_wer is not None else None,
        "best_val_wer": round(best_wer, 5),
        "improved_over_baseline": (
            bool(best_wer < baseline_val_wer) if baseline_val_wer is not None else None
        ),
        "eval_is_partial": max_eval_batches is not None,
        "max_new_tokens": args.max_new_tokens,
        "elapsed_minutes": round((time.time() - t_start) / 60.0, 2),
        "history": history,
        "official_test": test_metrics,
    }
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n✓ Saved metrics -> {metrics_path}")
    print(f"✓ Saved {len(best_errors)} validation real-ASR error pairs -> {errors_path}")
    if test_errors_path is not None:
        print(f"✓ Saved official test predictions (eval-only, do NOT train on) -> {test_errors_path}")

    if args.push_to_hub:
        artifact_files = [metrics_path, split_path, errors_path]
        if args.eval_test:
            if test_errors_path is None:
                raise RuntimeError("--eval-test was enabled but official_test_asr_errors.jsonl was not created.")
            artifact_files.append(test_errors_path)
        push_artifacts_to_hub(
            best_checkpoint_dir=best_dir,
            artifact_files=artifact_files,
            hub_repo=args.hub_repo,
            private=not args.public_hub,
        )

    return metrics_payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Whisper-large-v3-turbo on VAANI Marwari+Rajasthani."
    )
    parser.add_argument("--mode", choices=["dryrun", "full_bf16"], default="dryrun")
    parser.add_argument("--source", choices=["vaani", "synthetic"], default="vaani")
    parser.add_argument("--split-policy", choices=["official", "speaker_disjoint"], default="official")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--strict-speaker-id", action="store_true")
    parser.add_argument("--select-metric-language", default="Marwari")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--subsets", nargs="+", default=list(DEFAULT_SUBSETS))
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--max-clips-per-lang", type=int, default=None)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--data-audit-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=WHISPER_EVAL_MAX_NEW_TOKENS)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--skip-baseline-eval", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/whisper_marwari")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--push-every-epoch", action="store_true")
    parser.add_argument("--hub-repo", default="Ved-iitm/whisper-v3-turbo-marwari-vaani")
    parser.add_argument("--public-hub", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train_whisper(parse_args())
