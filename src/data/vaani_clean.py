"""
VAANI Speech Data Cleaning, Audio Extraction & Speaker-Disjoint Splitting (Zero Black Boxes).

Encodes the production gotchas empirically verified in Module 4:
1. VAANI transcript markup poisoning: strip <...>, [...], {...}, -- and drop [unintelligible]/[inaudible].
2. Hidden Speaker IDs: VAANI has no `speaker_id` column and rows are grouped sequentially by district/speaker.
   Extract speaker ID from filenames like:
   `IISc_VaaniProject_S_Rajasthan_Churu_111812_11711123_Churu-SPECIFIC_00668_0_7172.wav` -> "111812".
3. Hugging Face `datasets >= 4.x` `AudioDecoder`: `row["audio"]` may be a `torchcodec.AudioDecoder`
   rather than a plain dict (calling `.get("path")` raises AttributeError). `extract_audio()` handles both.
4. Strict speaker-disjoint train/val splits: mathematically assert `train_speakers & val_speakers == set()`
   and balance by speech duration (not naive speaker count) stratified by language.
"""

from __future__ import annotations

import io
import logging
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_UNINTELLIGIBLE_RE = re.compile(r"\[\s*(?:unintelligible|inaudible)\s*\]", re.IGNORECASE)
_VAANI_MARKUP_RE = re.compile(r"<[^>]+>|\[[^\]]+\]|\{[^}]+\}")
_DISFLUENCY_DASH_RE = re.compile(r"--+")
_WHITESPACE_RE = re.compile(r"\s+")
_VAANI_SPEAKER_RE = re.compile(r"IISc_VaaniProject_[^_]+_[^_]+_[^_]+_(\d+)_\d+")


def clean_vaani_transcript(raw: Optional[str], min_chars: int = 3) -> Optional[str]:
    """
    Clean raw VAANI Devanagari transcript for ASR training.

    Returns None if the clip should be dropped (empty, contains [unintelligible]/[inaudible],
    or fewer than `min_chars` non-space characters remain after stripping markup).
    """
    if not raw or not isinstance(raw, str):
        return None
    if _UNINTELLIGIBLE_RE.search(raw):
        return None

    text = unicodedata.normalize("NFC", raw)
    # Strip inline VAANI annotations: <noise>, </noise>, <pause>, <horn></horn>, [breathing], {building}
    text = _VAANI_MARKUP_RE.sub(" ", text)
    # Strip disfluency dashes (--)
    text = _DISFLUENCY_DASH_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()

    if len(text.replace(" ", "")) < min_chars:
        return None
    return text


def get_audio_path(audio_obj: Any) -> Optional[str]:
    """
    Safely extract the source filename/path from either:
    - a plain dict (`datasets < 4.x` or synthetic records), or
    - a `datasets >= 4.x` `torchcodec.AudioDecoder` wrapper.
    """
    if audio_obj is None:
        return None
    if isinstance(audio_obj, dict):
        path = audio_obj.get("path")
        return str(path) if path else None

    for attr in ("path", "_path"):
        val = getattr(audio_obj, attr, None)
        if val:
            return str(val)

    meta = getattr(audio_obj, "metadata", None)
    if meta is not None:
        meta_path = getattr(meta, "path", None)
        if meta_path:
            return str(meta_path)

    hf_encoded = getattr(audio_obj, "_hf_encoded", None)
    if isinstance(hf_encoded, dict) and hf_encoded.get("path"):
        return str(hf_encoded["path"])

    return None


def _to_mono_float32(arr: Any) -> np.ndarray:
    """Convert waveform array/tensor to 1D float32 numpy mono array."""
    if hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        arr = arr.detach().cpu().numpy()
    wav = np.asarray(arr, dtype=np.float32)
    if wav.ndim == 1:
        return wav
    if wav.ndim == 2:
        # Handle (channels, samples) vs (samples, channels)
        if wav.shape[0] <= 8 and wav.shape[1] > wav.shape[0]:
            return wav.mean(axis=0).astype(np.float32, copy=False)
        return wav.mean(axis=1).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported waveform ndim={wav.ndim}, shape={wav.shape}")


def _resample_if_needed(wav: np.ndarray, sr: int, target_sr: Optional[int]) -> Tuple[np.ndarray, int]:
    """Resample 1D float32 waveform to `target_sr` if requested and mismatched."""
    if target_sr is None or sr == target_sr:
        return wav, sr
    import librosa

    resampled = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return np.asarray(resampled, dtype=np.float32), int(target_sr)


def extract_audio(
    audio_obj: Any,
    target_sr: Optional[int] = None,
) -> Tuple[np.ndarray, int, Optional[str]]:
    """
    Extract `(mono_float32_array, sampling_rate, audio_path)` safely across:
    1. Decoded dicts (`datasets < 4.x` or synthetic records: `{"array", "sampling_rate", "path"}`),
    2. Undecoded HF `Audio(decode=False)` dicts (`{"bytes", "path"}`) decoded via `soundfile`
       (avoids `torchcodec`/FFmpeg ABI failures on CPU laptops and AMD ROCm MI300X),
    3. `torchcodec.AudioDecoder` (`get_all_samples()`),
    4. `datasets >= 4.x` mapping-style `AudioDecoder` (`audio_obj["array"]`).
    """
    path = get_audio_path(audio_obj)

    if isinstance(audio_obj, dict):
        if "array" in audio_obj and "sampling_rate" in audio_obj:
            wav = _to_mono_float32(audio_obj["array"])
            return (*_resample_if_needed(wav, int(audio_obj["sampling_rate"]), target_sr), path)

        raw_bytes = audio_obj.get("bytes")
        if raw_bytes is not None:
            import soundfile as sf

            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            wav = _to_mono_float32(data)
            return (*_resample_if_needed(wav, int(sr), target_sr), path)

        if path and Path(path).exists():
            import soundfile as sf

            data, sr = sf.read(path, dtype="float32", always_2d=False)
            wav = _to_mono_float32(data)
            return (*_resample_if_needed(wav, int(sr), target_sr), path)

        raise KeyError(
            "Audio dict must contain ('array', 'sampling_rate'), non-empty 'bytes', or an existing 'path'."
        )

    # Official torchcodec AudioDecoder API
    if hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        wav = _to_mono_float32(samples.data)
        return (*_resample_if_needed(wav, int(samples.sample_rate), target_sr), path)

    # Hugging Face datasets 4.x/5.x AudioDecoder mapping-style access (`row["audio"]["array"]`)
    try:
        arr = audio_obj["array"]
        sr = audio_obj["sampling_rate"]
        wav = _to_mono_float32(arr)
        return (*_resample_if_needed(wav, int(sr), target_sr), path)
    except Exception as exc:
        raise TypeError(
            f"Unsupported audio object type {type(audio_obj).__name__}; expected dict or AudioDecoder."
        ) from exc


def parse_speaker_id(
    audio_path: Optional[str],
    fallback_district: Optional[str] = None,
    fallback_idx: Optional[int] = None,
    strict: bool = False,
) -> str:
    """
    Parse the embedded VAANI speaker ID from filenames like:
      IISc_VaaniProject_S_Rajasthan_Churu_111812_11711123_Churu-SPECIFIC_00668_0_7172.wav
    -> "111812".
    """
    if audio_path:
        basename = Path(str(audio_path)).name
        parts = basename.split("_")
        if (
            len(parts) >= 6
            and parts[0] == "IISc"
            and parts[1] == "VaaniProject"
            and parts[5].isdigit()
        ):
            return parts[5]

        match = _VAANI_SPEAKER_RE.search(basename)
        if match:
            return match.group(1)

    if strict:
        raise ValueError(f"Could not parse VAANI speaker_id from audio_path={audio_path!r}")

    dist = (fallback_district or "nodist").replace(" ", "_")
    idx_tag = str(fallback_idx) if fallback_idx is not None else "noidx"
    return f"unknown_{dist}_{idx_tag}"


def clean_and_filter_vaani_rows(
    rows: Iterable[Dict[str, Any]],
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 29.5,
    target_sr: Optional[int] = 16_000,
    strict_speaker_id: bool = False,
    keep_audio_array: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Clean raw VAANI rows, drop [unintelligible]/short/long clips, and attach `speaker_id` + `duration`.

    Whisper's Log-Mel encoder operates on fixed 30s windows at 16 kHz, so `max_duration_sec=29.5`
    prevents silent truncation and `target_sr=16_000` guarantees 16 kHz waveforms even with `Audio(decode=False)`.
    """
    cleaned: List[Dict[str, Any]] = []
    stats = {
        "total_seen": 0,
        "kept": 0,
        "dropped_unintelligible": 0,
        "dropped_empty_or_short": 0,
        "dropped_duration": 0,
        "unknown_speaker_ids": 0,
    }

    for idx, row in enumerate(rows):
        stats["total_seen"] += 1
        raw_tx = row.get("transcript") or ""
        if _UNINTELLIGIBLE_RE.search(raw_tx):
            stats["dropped_unintelligible"] += 1
            continue

        clean_tx = clean_vaani_transcript(raw_tx)
        if clean_tx is None:
            stats["dropped_empty_or_short"] += 1
            continue

        wav, sr, audio_path = extract_audio(row["audio"], target_sr=target_sr)
        duration = len(wav) / float(sr) if sr > 0 else 0.0
        if duration < min_duration_sec or duration > max_duration_sec:
            stats["dropped_duration"] += 1
            continue

        speaker_id = parse_speaker_id(
            audio_path,
            fallback_district=row.get("district"),
            fallback_idx=idx,
            strict=strict_speaker_id,
        )
        if speaker_id.startswith("unknown_"):
            stats["unknown_speaker_ids"] += 1

        record: Dict[str, Any] = {
            "speaker_id": speaker_id,
            "audio_path": audio_path,
            "language": row.get("language") or "unknown",
            "district": row.get("district") or "unknown",
            "gender": row.get("gender") or "unknown",
            "raw_transcript": raw_tx,
            "transcript": clean_tx,
            "sampling_rate": sr,
            "duration": duration,
        }
        if keep_audio_array:
            record["audio_array"] = wav
        cleaned.append(record)
        stats["kept"] += 1

    return cleaned, stats


def speaker_disjoint_split(
    records: Sequence[Dict[str, Any]],
    val_ratio: float = 0.10,
    seed: int = 42,
    speaker_key: str = "speaker_id",
    stratify_key: Optional[str] = "language",
    weight_key: Optional[str] = "duration",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split records into `(train, val)` with **strict zero speaker overlap**.

    Why not just split 10% of speaker IDs?
    Speaker clip counts in VAANI are heavily skewed; assigning speakers using greedy
    duration-balanced selection within each stratum (e.g., Marwari and Rajasthani)
    keeps the validation fraction close to `val_ratio` while guaranteeing 0% speaker leakage.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if not records:
        return [], []

    # 1. Group every record by speaker_id (atomic unit — never split across train/val)
    by_speaker: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if speaker_key not in rec or not rec[speaker_key]:
            raise KeyError(f"Record missing non-empty {speaker_key!r}")
        by_speaker[str(rec[speaker_key])].append(rec)

    if len(by_speaker) < 2:
        raise ValueError(
            f"Need at least 2 distinct speakers for a speaker-disjoint split, got {len(by_speaker)}"
        )

    # 2. Assign each speaker a single primary stratum (majority by weight) so a rare
    #    multi-language speaker can never leak across splits.
    speaker_weight: Dict[str, float] = {}
    stratum_speakers: Dict[str, List[str]] = defaultdict(list)

    for spk, spk_recs in by_speaker.items():
        if weight_key and all(weight_key in r for r in spk_recs):
            w = float(sum(float(r[weight_key]) for r in spk_recs))
        else:
            w = float(len(spk_recs))
        speaker_weight[spk] = w

        if stratify_key:
            strata_weights: Dict[str, float] = defaultdict(float)
            for r in spk_recs:
                sval = str(r.get(stratify_key, "unknown"))
                rw = float(r[weight_key]) if (weight_key and weight_key in r) else 1.0
                strata_weights[sval] += rw
            primary_stratum = max(strata_weights.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            primary_stratum = "_all"
        stratum_speakers[primary_stratum].append(spk)

    # 3. Deterministic greedy duration-balanced assignment per stratum
    rng = random.Random(seed)
    val_speakers: set[str] = set()
    train_speakers: set[str] = set()

    for stratum in sorted(stratum_speakers.keys()):
        spks = sorted(stratum_speakers[stratum])
        rng.shuffle(spks)

        if len(spks) == 1:
            # Keep single-speaker strata in train (we'll enforce global non-empty val below)
            train_speakers.add(spks[0])
            continue

        total_w = sum(speaker_weight[s] for s in spks)
        target_val_w = total_w * val_ratio

        chosen_val: List[str] = []
        current_val_w = 0.0

        # Order speakers in shuffled order, greedily taking speakers that move closer to target_val_w
        # while always leaving at least 1 speaker for train.
        for spk in spks:
            if len(chosen_val) >= len(spks) - 1:
                break
            w = speaker_weight[spk]
            if abs((current_val_w + w) - target_val_w) < abs(current_val_w - target_val_w):
                chosen_val.append(spk)
                current_val_w += w

        # Ensure at least 1 validation speaker in multi-speaker strata if ratio is reachable
        if not chosen_val:
            smallest = min(spks, key=lambda s: speaker_weight[s])
            chosen_val.append(smallest)

        chosen_set = set(chosen_val)
        val_speakers.update(chosen_set)
        train_speakers.update(set(spks) - chosen_set)

    # Edge fallback: if all strata were single-speaker, move smallest speaker to val
    if not val_speakers:
        smallest = min(by_speaker.keys(), key=lambda s: speaker_weight[s])
        train_speakers.remove(smallest)
        val_speakers.add(smallest)

    # Hard mathematical zero-leakage invariant
    overlap = train_speakers & val_speakers
    assert not overlap, f"FATAL: speaker leakage detected: {overlap}"

    train_records = [r for r in records if str(r[speaker_key]) in train_speakers]
    val_records = [r for r in records if str(r[speaker_key]) in val_speakers]
    return train_records, val_records


def summarize_split(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    speaker_key: str = "speaker_id",
    duration_key: str = "duration",
    language_key: str = "language",
    district_key: str = "district",
) -> Dict[str, Any]:
    """Compute auditable summary stats for train/val speaker-disjoint splits."""
    train_spks = {str(r[speaker_key]) for r in train_records}
    val_spks = {str(r[speaker_key]) for r in val_records}
    overlap = train_spks & val_spks

    train_sec = sum(float(r.get(duration_key, 0.0)) for r in train_records)
    val_sec = sum(float(r.get(duration_key, 0.0)) for r in val_records)
    total_sec = train_sec + val_sec

    return {
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "train_speakers": len(train_spks),
        "val_speakers": len(val_spks),
        "speaker_overlap": len(overlap),
        "train_hours": round(train_sec / 3600.0, 4),
        "val_hours": round(val_sec / 3600.0, 4),
        "val_duration_fraction": round(val_sec / total_sec, 4) if total_sec > 0 else 0.0,
        "train_languages": dict(Counter(r.get(language_key, "unknown") for r in train_records)),
        "val_languages": dict(Counter(r.get(language_key, "unknown") for r in val_records)),
        "train_districts": len({r.get(district_key, "unknown") for r in train_records}),
        "val_districts": len({r.get(district_key, "unknown") for r in val_records}),
    }
