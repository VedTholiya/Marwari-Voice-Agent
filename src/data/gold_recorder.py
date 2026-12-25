"""
Core audio processing, quality control, and thread-safe storage for the
100-clip Marwari Gold Eval recording pipeline.

Design goals:
- Zero `ffmpeg` requirement for browser recordings: the web UI captures raw PCM WAV,
  and this module resamples with anti-aliased polyphase filtering (`scipy.signal.resample_poly`)
  to 16,000 Hz mono 16-bit PCM WAV (`marwari_gold_eval_kit/audio/gold_XXX.wav`).
- Automated per-clip QC: duration, peak amplitude, clipping ratio, RMS loudness (dBFS),
  and leading/trailing silence checks. Rejects accidental taps (<0.35s) or muted mics
  before overwriting any existing clip.
- Stratified speaker slices: preserves exact Batch #1 (30 starter clips from
  `gold_eval_recording_sheet.md`) and splits Batch #2 (70 clips) into `batch2_a` (35)
  and `batch2_b` (35) stratified by `(intent, difficulty)` so `spk_02` and `spk_03`
  do not confound speaker voice with intent or difficulty.
- Atomic, lock-protected writes to both WAV files, `marwari_gold_100_prompts.jsonl`
  (updating only `speaker_id`), and `audio/recording_manifest.json` so concurrent
  remote speakers cannot corrupt files.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import tempfile
import threading
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SAMPLE_RATE = 16_000
SUPPORTED_AUDIO_EXTS = (".wav", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".aac", ".webm")

# Exact 30 starter clips from marwari_gold_eval_kit/gold_eval_recording_sheet.md
BATCH1_IDS: Tuple[str, ...] = (
    "gold_001",
    "gold_002",
    "gold_003",
    "gold_004",
    "gold_005",
    "gold_006",
    "gold_007",
    "gold_008",
    "gold_009",
    "gold_010",
    "gold_031",
    "gold_032",
    "gold_033",
    "gold_034",
    "gold_035",
    "gold_036",
    "gold_051",
    "gold_052",
    "gold_053",
    "gold_054",
    "gold_055",
    "gold_056",
    "gold_057",
    "gold_058",
    "gold_076",
    "gold_077",
    "gold_078",
    "gold_091",
    "gold_092",
    "gold_093",
)
BATCH1_ID_SET = frozenset(BATCH1_IDS)

# Stratified 15 + 15 split of Batch #1 so two speakers (spk_01 & spk_02) each cover
# every Batch #1 intent without confounding speaker identity with intent.
# Keeps already-recorded `gold_001` in `batch1_a` (spk_01).
BATCH1_A_IDS: Tuple[str, ...] = (
    "gold_001",
    "gold_003",
    "gold_005",
    "gold_007",
    "gold_009",
    "gold_031",
    "gold_033",
    "gold_035",
    "gold_051",
    "gold_053",
    "gold_055",
    "gold_057",
    "gold_076",
    "gold_078",
    "gold_091",
)
BATCH1_B_IDS: Tuple[str, ...] = (
    "gold_002",
    "gold_004",
    "gold_006",
    "gold_008",
    "gold_010",
    "gold_032",
    "gold_034",
    "gold_036",
    "gold_052",
    "gold_054",
    "gold_056",
    "gold_058",
    "gold_077",
    "gold_092",
    "gold_093",
)
BATCH1_A_ID_SET = frozenset(BATCH1_A_IDS)
BATCH1_B_ID_SET = frozenset(BATCH1_B_IDS)

VALID_SLICES = ("all", "batch1", "batch1_a", "batch1_b", "batch2", "batch2_a", "batch2_b")
_SPEAKER_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}$")

# Quality control thresholds
MIN_ACCEPT_DURATION_SEC = 0.35
MIN_WARN_DURATION_SEC = 0.80
MAX_WARN_DURATION_SEC = 25.0
MAX_ACCEPT_DURATION_SEC = 45.0
DEAD_MIC_PEAK = 0.002
QUIET_RMS_DBFS = -40.0
QUIET_PEAK = 0.025
CLIP_THRESHOLD = 0.985
CLIP_WARN_RATIO = 0.005


class AudioDecodeError(ValueError):
    """Raised when uploaded audio bytes cannot be decoded."""


class AudioQualityError(ValueError):
    """Raised when a recording fails hard quality checks (e.g., muted mic or <0.35s tap)."""


@dataclass
class AudioQCReport:
    duration_sec: float
    sample_rate: int
    source_sample_rate: int
    peak_amplitude: float
    rms_dbfs: float
    clipped_ratio: float
    leading_silence_sec: float
    trailing_silence_sec: float
    qc_status: str  # "pass" | "warn" | "fail"
    qc_warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_speaker_id(speaker_id: str) -> str:
    cleaned = speaker_id.strip()
    if not _SPEAKER_ID_RE.match(cleaned):
        raise ValueError(
            "speaker_id must be 1-32 chars using letters, digits, '_' or '-' (e.g., spk_01)."
        )
    return cleaned


def compute_slice_assignments(records: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """
    Assign each clip ID to its primary recording slice:
    - `batch1_a` (15 clips, stratified across Batch #1 intents, spk_01 including gold_001)
    - `batch1_b` (15 clips, stratified across Batch #1 intents, spk_02)
    - `batch2_a` (35 clips, stratified across Batch #2 intent + difficulty)
    - `batch2_b` (35 clips, stratified across Batch #2 intent + difficulty)

    Stratifying both Batch #1 and Batch #2 across intents prevents confounding
    speaker identity with intent or query difficulty.
    """
    assignments: Dict[str, str] = {}
    batch2_buckets: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    for rec in records:
        clip_id = rec["id"]
        if clip_id in BATCH1_A_ID_SET:
            assignments[clip_id] = "batch1_a"
        elif clip_id in BATCH1_B_ID_SET:
            assignments[clip_id] = "batch1_b"
        else:
            key = (str(rec.get("intent", "")), str(rec.get("difficulty", "")))
            batch2_buckets[key].append(clip_id)

    # Alternate assignment within each (intent, difficulty) bucket, balancing totals
    count_a = 0
    count_b = 0
    for key in sorted(batch2_buckets.keys()):
        ids = sorted(batch2_buckets[key])
        start_with_a = count_a <= count_b
        for idx, clip_id in enumerate(ids):
            use_a = (idx % 2 == 0) if start_with_a else (idx % 2 == 1)
            if use_a:
                assignments[clip_id] = "batch2_a"
                count_a += 1
            else:
                assignments[clip_id] = "batch2_b"
                count_b += 1

    return assignments


def clip_in_slice(clip_id: str, primary_slice: str, requested_slice: str) -> bool:
    if requested_slice == "all":
        return True
    if requested_slice == "batch1":
        return primary_slice in ("batch1_a", "batch1_b")
    if requested_slice == "batch2":
        return primary_slice in ("batch2_a", "batch2_b")
    return primary_slice == requested_slice


def decode_audio_bytes(raw_bytes: bytes, filename: str = "clip.wav") -> Tuple[np.ndarray, int]:
    """
    Decode audio bytes into a float32 2D array (num_samples, num_channels) and sample rate.

    Uses `soundfile` directly (WAV/FLAC/OGG, zero ffmpeg needed). Falls back to `pydub`
    only for compressed formats like M4A/MP3/WEBM when `ffmpeg` is installed.
    """
    if not raw_bytes:
        raise AudioDecodeError("Uploaded audio payload is empty.")

    buf = io.BytesIO(raw_bytes)
    try:
        data, sr = sf.read(buf, dtype="float32", always_2d=True)
        if data.size == 0 or sr <= 0:
            raise AudioDecodeError("Decoded audio contains zero samples.")
        return np.asarray(data, dtype=np.float32), int(sr)
    except Exception as sf_err:
        ext = Path(filename).suffix.lower().lstrip(".")
        try:
            from pydub import AudioSegment

            seg = AudioSegment.from_file(io.BytesIO(raw_bytes), format=ext or None)
            sr = int(seg.frame_rate)
            channels = int(seg.channels)
            sample_width = int(seg.sample_width)
            samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
            max_val = float(1 << (8 * sample_width - 1))
            samples = samples / max_val
            if channels > 1:
                samples = samples.reshape(-1, channels)
            else:
                samples = samples.reshape(-1, 1)
            if samples.size == 0 or sr <= 0:
                raise AudioDecodeError("Decoded compressed audio contains zero samples.")
            return samples, sr
        except AudioDecodeError:
            raise
        except FileNotFoundError as ffmpeg_err:
            raise AudioDecodeError(
                f"Could not decode '{filename}' via soundfile ({sf_err}) and `ffmpeg` is not "
                "installed for compressed formats. Record directly in the browser (sends WAV) "
                "or install ffmpeg (`sudo apt-get install -y ffmpeg`)."
            ) from ffmpeg_err
        except Exception as pydub_err:
            raise AudioDecodeError(
                f"Failed to decode audio '{filename}': soundfile={sf_err}; fallback={pydub_err}"
            ) from pydub_err


def resample_to_mono_16k(
    samples_2d: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Downmix to mono float32 and resample cleanly via polyphase FIR filtering."""
    if samples_2d.ndim == 2:
        mono = np.mean(samples_2d, axis=1, dtype=np.float32)
    else:
        mono = np.asarray(samples_2d, dtype=np.float32)

    if orig_sr != target_sr:
        gcd = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(orig_sr) // gcd
        mono = resample_poly(mono, up, down).astype(np.float32)

    # Remove tiny DC offset (common on phone / laptop electret mics)
    if mono.size > 0:
        mono = mono - float(np.mean(mono))

    return np.clip(mono, -1.0, 1.0).astype(np.float32)


def _measure_edge_silence(
    mono: np.ndarray,
    sample_rate: int,
    frame_ms: int = 20,
    silence_dbfs: float = -40.0,
) -> Tuple[float, float]:
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(mono) // frame_len
    if n_frames == 0:
        return 0.0, 0.0
    framed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
    dbfs = 20.0 * np.log10(rms + 1e-12)
    active = np.where(dbfs >= silence_dbfs)[0]
    if active.size == 0:
        total = len(mono) / float(sample_rate)
        return total, total
    lead_sec = float(active[0] * frame_len) / float(sample_rate)
    trail_frames = n_frames - 1 - int(active[-1])
    trail_sec = float(trail_frames * frame_len) / float(sample_rate)
    return round(lead_sec, 3), round(trail_sec, 3)


def evaluate_audio_qc(
    mono_16k: np.ndarray,
    source_sample_rate: int,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> AudioQCReport:
    """Compute acoustic quality metrics and classify clip as pass / warn / fail."""
    duration_sec = float(len(mono_16k)) / float(sample_rate)
    peak = float(np.max(np.abs(mono_16k))) if mono_16k.size else 0.0
    rms = float(np.sqrt(np.mean(mono_16k * mono_16k))) if mono_16k.size else 0.0
    rms_dbfs = float(20.0 * np.log10(rms + 1e-12))
    clipped_ratio = float(np.mean(np.abs(mono_16k) >= CLIP_THRESHOLD)) if mono_16k.size else 0.0
    lead_sil, trail_sil = _measure_edge_silence(mono_16k, sample_rate)

    warnings: List[str] = []
    hard_fail = False

    if duration_sec < MIN_ACCEPT_DURATION_SEC:
        hard_fail = True
        warnings.append(
            f"Recording too short ({duration_sec:.2f}s < {MIN_ACCEPT_DURATION_SEC:.2f}s). "
            "Tap Record, speak the full sentence, then tap Stop."
        )
    elif duration_sec > MAX_ACCEPT_DURATION_SEC:
        hard_fail = True
        warnings.append(
            f"Recording too long ({duration_sec:.1f}s > {MAX_ACCEPT_DURATION_SEC:.0f}s). "
            "Record one sentence per clip."
        )

    if peak < DEAD_MIC_PEAK:
        hard_fail = True
        warnings.append(
            "No speech detected (near-zero microphone signal). Check mic permission or unmute."
        )

    if not hard_fail:
        if duration_sec < MIN_WARN_DURATION_SEC:
            warnings.append(
                f"Very short clip ({duration_sec:.2f}s). Verify the full sentence was captured."
            )
        elif duration_sec > MAX_WARN_DURATION_SEC:
            warnings.append(
                f"Long clip ({duration_sec:.1f}s). Whisper chunks at 30s; keep sentences concise."
            )
        if rms_dbfs < QUIET_RMS_DBFS or peak < QUIET_PEAK:
            warnings.append(
                f"Audio is quiet ({rms_dbfs:.1f} dBFS). Hold the phone ~15-20 cm away and speak naturally."
            )
        if clipped_ratio > CLIP_WARN_RATIO:
            warnings.append(
                f"Audio clipping detected ({clipped_ratio * 100:.2f}% samples saturated). "
                "Hold the mic slightly farther away."
            )

    if hard_fail:
        status = "fail"
    elif warnings:
        status = "warn"
    else:
        status = "pass"

    return AudioQCReport(
        duration_sec=round(duration_sec, 3),
        sample_rate=sample_rate,
        source_sample_rate=int(source_sample_rate),
        peak_amplitude=round(peak, 4),
        rms_dbfs=round(rms_dbfs, 2),
        clipped_ratio=round(clipped_ratio, 5),
        leading_silence_sec=lead_sil,
        trailing_silence_sec=trail_sil,
        qc_status=status,
        qc_warnings=warnings,
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_wav_16k(path: Path, mono_16k: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.", suffix=".tmp.wav")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(str(tmp_path), mono_16k, sample_rate, subtype="PCM_16", format="WAV")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_existing_audio(base_dir: Path, expected_rel_path: str) -> Optional[Path]:
    """Find an existing recorded clip for a prompt, preferring canonical .wav."""
    exact = base_dir / expected_rel_path
    if exact.exists():
        return exact
    stem_dir = exact.parent
    stem = exact.stem
    for ext in SUPPORTED_AUDIO_EXTS:
        cand = stem_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


class GoldEvalStore:
    """Thread-safe manager for prompts JSONL, 16 kHz WAV clips, and QC manifest."""

    def __init__(self, jsonl_path: Path | str) -> None:
        self.jsonl_path = Path(jsonl_path).resolve()
        self.base_dir = self.jsonl_path.parent
        self.audio_dir = self.base_dir / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.audio_dir / "recording_manifest.json"
        self._lock = threading.RLock()

        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"Prompts JSONL not found: {self.jsonl_path}")

    def _read_jsonl_unlocked(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with open(self.jsonl_path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def _write_jsonl_unlocked(self, rows: Sequence[Dict[str, Any]]) -> None:
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        _atomic_write_text(self.jsonl_path, "\n".join(lines) + "\n")

    def _read_manifest_unlocked(self) -> Dict[str, Dict[str, Any]]:
        if not self.manifest_path.exists():
            return {}
        try:
            with open(self.manifest_path, encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_manifest_unlocked(self, manifest: Dict[str, Dict[str, Any]]) -> None:
        _atomic_write_text(
            self.manifest_path,
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )

    def _ordered_records_unlocked(self) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
        rows = self._read_jsonl_unlocked()
        slice_map = compute_slice_assignments(rows)
        batch1_rank = {cid: idx for idx, cid in enumerate(BATCH1_IDS)}
        # Present Batch #1 first (matching recording sheet), then Batch #2 sorted by ID
        ordered = sorted(
            rows,
            key=lambda r: (
                0 if r["id"] in batch1_rank else 1,
                batch1_rank.get(r["id"], 9999),
                r["id"],
            ),
        )
        return ordered, slice_map

    def _build_clip_view(
        self,
        rec: Dict[str, Any],
        primary_slice: str,
        manifest: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        clip_id = rec["id"]
        audio_path = resolve_existing_audio(self.base_dir, rec["audio_file"])
        recorded = audio_path is not None and audio_path.exists()
        meta = manifest.get(clip_id, {})

        duration_sec = meta.get("duration_sec")
        if recorded and duration_sec is None and audio_path is not None:
            try:
                info = sf.info(str(audio_path))
                duration_sec = round(float(info.duration), 3)
            except Exception:
                duration_sec = None

        return {
            "id": clip_id,
            "slice": primary_slice,
            "batch": "batch1" if primary_slice in ("batch1_a", "batch1_b") else "batch2",
            "speaker_id": rec.get("speaker_id", "spk_01"),
            "intent": rec["intent"],
            "difficulty": rec["difficulty"],
            "transcript_marwari": rec["transcript_marwari"],
            "english_gloss": rec["english_gloss"],
            "domain_entities": rec.get("domain_entities", []),
            "recorded": recorded,
            "audio_file": audio_path.name if audio_path is not None else None,
            "duration_sec": duration_sec,
            "rms_dbfs": meta.get("rms_dbfs"),
            "peak_amplitude": meta.get("peak_amplitude"),
            "clipped_ratio": meta.get("clipped_ratio"),
            "qc_status": meta.get("qc_status") if recorded else None,
            "qc_warnings": meta.get("qc_warnings", []) if recorded else [],
            "recorded_at": meta.get("recorded_at") if recorded else None,
        }

    def list_clips(self, slice_name: str = "all") -> List[Dict[str, Any]]:
        if slice_name not in VALID_SLICES:
            raise ValueError(f"Unknown slice '{slice_name}'. Must be one of {VALID_SLICES}.")
        with self._lock:
            ordered, slice_map = self._ordered_records_unlocked()
            manifest = self._read_manifest_unlocked()
            result = []
            for rec in ordered:
                primary_slice = slice_map[rec["id"]]
                if clip_in_slice(rec["id"], primary_slice, slice_name):
                    result.append(self._build_clip_view(rec, primary_slice, manifest))
            return result

    def get_clip(self, clip_id: str) -> Dict[str, Any]:
        with self._lock:
            ordered, slice_map = self._ordered_records_unlocked()
            manifest = self._read_manifest_unlocked()
            for rec in ordered:
                if rec["id"] == clip_id:
                    return self._build_clip_view(rec, slice_map[clip_id], manifest)
        raise KeyError(f"Unknown clip ID: {clip_id}")

    def get_audio_file_path(self, clip_id: str) -> Optional[Path]:
        with self._lock:
            rows = self._read_jsonl_unlocked()
            for rec in rows:
                if rec["id"] == clip_id:
                    return resolve_existing_audio(self.base_dir, rec["audio_file"])
        raise KeyError(f"Unknown clip ID: {clip_id}")

    def save_clip_audio(
        self,
        clip_id: str,
        raw_bytes: bytes,
        filename: str = "recording.wav",
        speaker_id: str = "spk_01",
        source: str = "browser_mic",
        allowed_slice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Decode, resample to 16 kHz mono WAV, run QC, and atomically save clip + metadata."""
        clean_speaker = validate_speaker_id(speaker_id)

        # Decode and resample outside the store write lock to keep concurrent speakers fast
        samples_2d, orig_sr = decode_audio_bytes(raw_bytes, filename=filename)
        mono_16k = resample_to_mono_16k(samples_2d, orig_sr, TARGET_SAMPLE_RATE)
        qc = evaluate_audio_qc(mono_16k, source_sample_rate=orig_sr, sample_rate=TARGET_SAMPLE_RATE)

        if qc.qc_status == "fail":
            raise AudioQualityError(" ".join(qc.qc_warnings))

        with self._lock:
            rows = self._read_jsonl_unlocked()
            slice_map = compute_slice_assignments(rows)
            target_idx: Optional[int] = None
            for idx, rec in enumerate(rows):
                if rec["id"] == clip_id:
                    target_idx = idx
                    break
            if target_idx is None:
                raise KeyError(f"Unknown clip ID: {clip_id}")

            primary_slice = slice_map[clip_id]
            if allowed_slice and not clip_in_slice(clip_id, primary_slice, allowed_slice):
                raise PermissionError(
                    f"Clip '{clip_id}' belongs to '{primary_slice}', outside allowed slice '{allowed_slice}'."
                )

            rec = rows[target_idx]
            target_wav = self.base_dir / rec["audio_file"]
            if target_wav.suffix.lower() != ".wav":
                target_wav = target_wav.with_suffix(".wav")

            _atomic_write_wav_16k(target_wav, mono_16k, TARGET_SAMPLE_RATE)

            # Remove any stale compressed copy (e.g., old .m4a) for the same clip stem
            for ext in SUPPORTED_AUDIO_EXTS:
                if ext == ".wav":
                    continue
                stale = target_wav.with_suffix(ext)
                if stale.exists():
                    stale.unlink(missing_ok=True)

            # Persist updated speaker_id in JSONL if changed
            if rec.get("speaker_id") != clean_speaker:
                rec["speaker_id"] = clean_speaker
                rows[target_idx] = rec
                self._write_jsonl_unlocked(rows)

            manifest = self._read_manifest_unlocked()
            manifest[clip_id] = {
                **qc.to_dict(),
                "speaker_id": clean_speaker,
                "source": source,
                "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self._write_manifest_unlocked(manifest)

            return self._build_clip_view(rec, primary_slice, manifest)

    def delete_clip_audio(self, clip_id: str) -> Dict[str, Any]:
        """Delete recorded audio for a clip (admin undo) while keeping the prompt intact."""
        with self._lock:
            rows = self._read_jsonl_unlocked()
            slice_map = compute_slice_assignments(rows)
            target_rec: Optional[Dict[str, Any]] = None
            for rec in rows:
                if rec["id"] == clip_id:
                    target_rec = rec
                    break
            if target_rec is None:
                raise KeyError(f"Unknown clip ID: {clip_id}")

            stem = (self.base_dir / target_rec["audio_file"]).with_suffix("")
            for ext in SUPPORTED_AUDIO_EXTS:
                cand = stem.with_suffix(ext)
                if cand.exists():
                    cand.unlink(missing_ok=True)

            manifest = self._read_manifest_unlocked()
            if clip_id in manifest:
                del manifest[clip_id]
                self._write_manifest_unlocked(manifest)

            return self._build_clip_view(target_rec, slice_map[clip_id], manifest)

    def get_summary(self) -> Dict[str, Any]:
        """Compute live dataset coverage, per-slice progress, speaker counts, and duration."""
        clips = self.list_clips("all")
        total = len(clips)
        recorded_clips = [c for c in clips if c["recorded"]]
        warn_clips = [c for c in recorded_clips if c["qc_status"] == "warn"]

        by_intent_total: Counter[str] = Counter()
        by_intent_done: Counter[str] = Counter()
        by_speaker: Counter[str] = Counter()
        slice_stats: Dict[str, Dict[str, Any]] = {
            name: {"total": 0, "recorded": 0, "warnings": 0, "next_unrecorded_id": None}
            for name in VALID_SLICES
        }

        total_duration_sec = 0.0
        for clip in clips:
            intent = clip["intent"]
            by_intent_total[intent] += 1
            if clip["recorded"]:
                by_intent_done[intent] += 1
                by_speaker[clip["speaker_id"]] += 1
                if clip["duration_sec"]:
                    total_duration_sec += float(clip["duration_sec"])

            for sname in VALID_SLICES:
                if clip_in_slice(clip["id"], clip["slice"], sname):
                    st = slice_stats[sname]
                    st["total"] += 1
                    if clip["recorded"]:
                        st["recorded"] += 1
                        if clip["qc_status"] == "warn":
                            st["warnings"] += 1
                    elif st["next_unrecorded_id"] is None:
                        st["next_unrecorded_id"] = clip["id"]

        return {
            "total": total,
            "recorded": len(recorded_clips),
            "remaining": total - len(recorded_clips),
            "warnings": len(warn_clips),
            "total_duration_sec": round(total_duration_sec, 1),
            "by_speaker": dict(sorted(by_speaker.items())),
            "by_intent": {
                intent: {
                    "recorded": by_intent_done[intent],
                    "total": by_intent_total[intent],
                }
                for intent in sorted(by_intent_total.keys())
            },
            "slices": slice_stats,
        }


def pack_and_push_gold_dataset(
    jsonl_path: Path | str,
    repo: str = "Ved-iitm/marwari-farmer-voice-eval-100",
    public: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Scan recorded gold clips, report speaker/intent/duration/format coverage,
    and optionally push as a 16 kHz Hugging Face Audio Dataset.
    """
    jsonl = Path(jsonl_path).resolve()
    base = jsonl.parent
    repo_root = base.parent

    # Load .env if python-dotenv is installed so HF_TOKEN works automatically
    try:
        from dotenv import load_dotenv

        env_file = repo_root / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)
    except Exception:
        pass

    rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    ext_counts: Counter[str] = Counter()
    intent_counts: Counter[str] = Counter()
    speaker_counts: Counter[str] = Counter()
    warnings: List[str] = []
    total_duration_sec = 0.0
    non_16k_files: List[str] = []

    with open(jsonl, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            audio_path = resolve_existing_audio(base, rec["audio_file"])
            if audio_path is None:
                missing.append(rec["id"])
                continue
            ext = audio_path.suffix.lower()
            ext_counts[ext] += 1
            intent_counts[rec["intent"]] += 1
            speaker = rec.get("speaker_id", "spk_01")
            speaker_counts[speaker] += 1

            if ext in {".wav", ".flac", ".ogg"}:
                try:
                    info = sf.info(str(audio_path))
                    total_duration_sec += float(info.duration)
                    if info.samplerate != TARGET_SAMPLE_RATE or info.channels != 1:
                        non_16k_files.append(
                            f"{audio_path.name} ({info.samplerate}Hz/{info.channels}ch)"
                        )
                except Exception:
                    pass

            rows.append(
                {
                    "id": rec["id"],
                    "audio": str(audio_path),
                    "speaker_id": speaker,
                    "intent": rec["intent"],
                    "difficulty": rec["difficulty"],
                    "transcript": rec["transcript_marwari"],
                    "english_gloss": rec["english_gloss"],
                    "expected_slots_json": json.dumps(rec["expected_slots"], ensure_ascii=False),
                    "domain_entities": rec["domain_entities"],
                }
            )

    non_wav = sorted({ext for ext in ext_counts if ext not in {".wav", ".flac", ".ogg"}})
    if non_wav:
        warnings.append(
            f"Compressed audio formats found ({', '.join(non_wav)}); ensure ffmpeg is installed "
            "or re-record via the web recorder for native 16 kHz mono WAV."
        )
    if non_16k_files:
        preview = ", ".join(non_16k_files[:5]) + (" ..." if len(non_16k_files) > 5 else "")
        warnings.append(
            f"{len(non_16k_files)} file(s) are not 16 kHz mono WAV ({preview})."
        )

    visibility = "public" if public else "private"
    summary: Dict[str, Any] = {
        "recorded_count": len(rows),
        "missing_count": len(missing),
        "missing_ids": missing,
        "total_duration_sec": round(total_duration_sec, 1),
        "by_format": dict(sorted(ext_counts.items())),
        "by_intent": dict(sorted(intent_counts.items())),
        "by_speaker": dict(sorted(speaker_counts.items())),
        "warnings": warnings,
        "repo": repo,
        "visibility": visibility,
        "url": f"https://huggingface.co/datasets/{repo}",
        "pushed": False,
    }

    if dry_run:
        return summary

    if not rows:
        raise ValueError(
            f"No audio files found yet in {base / 'audio'}. "
            "Record clips with scripts/record_gold_clips.sh first."
        )

    from datasets import Audio, Dataset
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or None
    try:
        HfApi(token=token).whoami()
    except Exception as auth_err:
        raise RuntimeError(
            "Hugging Face authentication missing. Run `.venv/bin/hf auth login` or set "
            "`HF_TOKEN` in `.env` before pushing."
        ) from auth_err

    ds = Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=TARGET_SAMPLE_RATE))
    ds.push_to_hub(repo, private=not public, token=token)
    summary["pushed"] = True
    return summary
