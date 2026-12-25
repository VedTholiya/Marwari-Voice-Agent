"""Unit and API tests for the Marwari Gold Eval audio recording and packing pipeline."""

from __future__ import annotations

import io
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from src.data.gold_recorder import (
    BATCH1_IDS,
    TARGET_SAMPLE_RATE,
    AudioDecodeError,
    AudioQualityError,
    GoldEvalStore,
    compute_slice_assignments,
    decode_audio_bytes,
    evaluate_audio_qc,
    pack_and_push_gold_dataset,
    resample_to_mono_16k,
)
from src.data.gold_recorder_app import AccessConfig, create_app

REAL_JSONL = Path(__file__).resolve().parents[1] / "marwari_gold_eval_kit" / "marwari_gold_100_prompts.jsonl"


def _make_wav_bytes(
    duration_sec: float = 2.0,
    sample_rate: int = 48_000,
    channels: int = 1,
    amplitude: float = 0.25,
    freq_hz: float = 220.0,
    pad_silence_sec: float = 0.25,
) -> bytes:
    """Synthesize a clean sine tone WAV in memory (simulating browser mic capture)."""
    n_total = int(round(duration_sec * sample_rate))
    n_pad = min(int(round(pad_silence_sec * sample_rate)), n_total // 4)
    n_tone = max(1, n_total - 2 * n_pad)
    t = np.arange(n_tone, dtype=np.float32) / float(sample_rate)
    tone = (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    mono = np.concatenate(
        [np.zeros(n_pad, dtype=np.float32), tone, np.zeros(n_pad, dtype=np.float32)]
    )
    if channels == 2:
        audio = np.stack([mono, mono * 0.8], axis=1)
    else:
        audio = mono
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, subtype="PCM_16", format="WAV")
    return buf.getvalue()


@pytest.fixture
def isolated_kit(tmp_path: Path) -> Path:
    """Copy the real 100-prompt JSONL into an isolated tmp dir so tests never touch repo data."""
    kit_dir = tmp_path / "marwari_gold_eval_kit"
    (kit_dir / "audio").mkdir(parents=True)
    dst = kit_dir / "marwari_gold_100_prompts.jsonl"
    shutil.copy2(REAL_JSONL, dst)
    return dst


def test_slice_partitioning_matches_recording_sheet_and_stratifies_batch2():
    rows = [json.loads(line) for line in REAL_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 100

    slices = compute_slice_assignments(rows)
    counts = Counter(slices.values())
    assert counts["batch1_a"] == 15
    assert counts["batch1_b"] == 15
    assert counts["batch2_a"] == 35
    assert counts["batch2_b"] == 35

    batch1_assigned = {cid for cid, s in slices.items() if s in ("batch1_a", "batch1_b")}
    assert batch1_assigned == set(BATCH1_IDS)
    assert slices["gold_001"] == "batch1_a"
    assert slices["gold_002"] == "batch1_b"

    # Verify intent stratification for BOTH Batch #1 (15+15) and Batch #2 (35+35)
    for slice_a, slice_b in (("batch1_a", "batch1_b"), ("batch2_a", "batch2_b")):
        intent_a = Counter(r["intent"] for r in rows if slices[r["id"]] == slice_a)
        intent_b = Counter(r["intent"] for r in rows if slices[r["id"]] == slice_b)
        for intent in set(intent_a) | set(intent_b):
            assert abs(intent_a[intent] - intent_b[intent]) <= 1, (
                f"Unbalanced intent '{intent}': {slice_a}={intent_a[intent]}, {slice_b}={intent_b[intent]}"
            )


@pytest.mark.parametrize("orig_sr,channels", [(48_000, 2), (44_100, 1), (16_000, 1)])
def test_decode_and_resample_to_16k_mono(orig_sr: int, channels: int):
    raw = _make_wav_bytes(duration_sec=2.0, sample_rate=orig_sr, channels=channels, amplitude=0.3)
    samples_2d, sr = decode_audio_bytes(raw, filename="test.wav")
    assert sr == orig_sr
    assert samples_2d.shape[1] == channels

    mono = resample_to_mono_16k(samples_2d, orig_sr, TARGET_SAMPLE_RATE)
    assert mono.ndim == 1
    assert abs(len(mono) - 2.0 * TARGET_SAMPLE_RATE) <= 20

    qc = evaluate_audio_qc(mono, source_sample_rate=orig_sr)
    assert qc.qc_status == "pass"
    assert qc.qc_warnings == []
    assert 1.95 <= qc.duration_sec <= 2.05


def test_audio_qc_catches_short_dead_quiet_and_clipped_takes():
    # Hard fail: accidental 0.2s tap
    short_mono = np.full(int(0.2 * TARGET_SAMPLE_RATE), 0.2, dtype=np.float32)
    assert evaluate_audio_qc(short_mono, 48_000).qc_status == "fail"

    # Hard fail: dead / muted mic
    dead_mono = np.zeros(int(2.0 * TARGET_SAMPLE_RATE), dtype=np.float32)
    assert evaluate_audio_qc(dead_mono, 48_000).qc_status == "fail"

    # Warning: very quiet audio
    t = np.arange(int(2.0 * TARGET_SAMPLE_RATE), dtype=np.float32) / TARGET_SAMPLE_RATE
    quiet_mono = (0.006 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    qc_quiet = evaluate_audio_qc(quiet_mono, 48_000)
    assert qc_quiet.qc_status == "warn"
    assert any("quiet" in w.lower() for w in qc_quiet.qc_warnings)

    # Warning: clipped audio
    clipped_mono = np.clip(3.0 * np.sin(2.0 * np.pi * 220.0 * t), -1.0, 1.0).astype(np.float32)
    qc_clip = evaluate_audio_qc(clipped_mono, 48_000)
    assert qc_clip.qc_status == "warn"
    assert any("clipping" in w.lower() for w in qc_clip.qc_warnings)


def test_decode_rejects_corrupt_bytes():
    with pytest.raises(AudioDecodeError):
        decode_audio_bytes(b"not valid audio bytes", filename="bad.wav")


def test_store_save_updates_wav_speaker_jsonl_and_manifest_atomically(isolated_kit: Path):
    store = GoldEvalStore(isolated_kit)
    wav_48k_stereo = _make_wav_bytes(duration_sec=2.4, sample_rate=48_000, channels=2, amplitude=0.35)

    # Save a clip as spk_02
    saved = store.save_clip_audio(
        clip_id="gold_011",
        raw_bytes=wav_48k_stereo,
        filename="gold_011.wav",
        speaker_id="spk_02",
        source="browser_mic",
    )
    assert saved["recorded"] is True
    assert saved["speaker_id"] == "spk_02"
    assert saved["qc_status"] == "pass"

    # Verify saved WAV on disk is exact 16 kHz mono PCM_16
    wav_path = isolated_kit.parent / "audio" / "gold_011.wav"
    assert wav_path.exists()
    info = sf.info(str(wav_path))
    assert info.samplerate == 16_000
    assert info.channels == 1
    assert info.subtype == "PCM_16"

    # Verify JSONL preserved Devanagari and schema while updating speaker_id
    rows = [json.loads(line) for line in isolated_kit.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 100
    rec_11 = next(r for r in rows if r["id"] == "gold_011")
    assert rec_11["speaker_id"] == "spk_02"
    assert "नागौर" in rec_11["transcript_marwari"]
    assert rec_11["expected_slots"]["crop"] == "jeera"

    # Verify bad take (<0.35s) does NOT overwrite good saved clip
    tiny_wav = _make_wav_bytes(duration_sec=0.15, sample_rate=16_000, amplitude=0.3, pad_silence_sec=0.0)
    with pytest.raises(AudioQualityError):
        store.save_clip_audio("gold_011", tiny_wav, speaker_id="spk_03")
    assert store.get_clip("gold_011")["speaker_id"] == "spk_02"

    # Verify pack_and_push_gold_dataset dry-run sees exact speaker & duration stats
    dry = pack_and_push_gold_dataset(isolated_kit, dry_run=True)
    assert dry["recorded_count"] == 1
    assert dry["missing_count"] == 99
    assert dry["by_speaker"] == {"spk_02": 1}
    assert dry["by_format"] == {".wav": 1}
    assert dry["warnings"] == []
    assert dry["total_duration_sec"] >= 2.0


def test_fastapi_auth_guest_isolation_and_recording_flow(isolated_kit: Path):
    access = AccessConfig.create_for_share(admin_pin="adm123")
    spk2_b1_token = next(k for k, s in access.guest_sessions.items() if s.allowed_slice == "batch1_b")
    spk2_token = next(k for k, s in access.guest_sessions.items() if s.allowed_slice == "batch2_a")

    app = create_app(
        jsonl_path=isolated_kit,
        repo="Ved-iitm/marwari-farmer-voice-eval-100",
        access_config=access,
        public_url="https://example.gradio.live",
    )
    client = TestClient(app)

    # 1. Unauthenticated requests blocked on /api/*
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/session").status_code == 401
    assert client.get("/api/clips").status_code == 401

    # 2. Admin can see all 4 share links (Admin + spk_02 batch1_b + spk_02 batch2_a + spk_03 batch2_b)
    r_sess = client.get("/api/session", headers={"X-Recorder-Key": "adm123"})
    assert r_sess.status_code == 200
    assert r_sess.json()["role"] == "admin"
    assert r_sess.json()["default_slice"] == "batch1_a"
    assert len(r_sess.json()["share_links"]) == 4

    # 2b. Batch #1B guest link (spk_02) sees exact 15 clips, can record gold_002, cannot touch gold_001
    b1b_clips = client.get("/api/clips", headers={"X-Recorder-Key": spk2_b1_token}).json()["clips"]
    assert len(b1b_clips) == 15
    assert b1b_clips[0]["id"] == "gold_002"
    good_wav_b1 = _make_wav_bytes(duration_sec=1.6, sample_rate=48_000, channels=1, amplitude=0.3)
    assert client.post(
        "/api/clips/gold_001",
        headers={"X-Recorder-Key": spk2_b1_token},
        files={"audio": ("gold_001.wav", good_wav_b1, "audio/wav")},
        data={"speaker_id": "spk_01"},
    ).status_code == 403
    r_b1b_ok = client.post(
        "/api/clips/gold_002",
        headers={"X-Recorder-Key": spk2_b1_token},
        files={"audio": ("gold_002.wav", good_wav_b1, "audio/wav")},
        data={"speaker_id": "spoofed"},
    )
    assert r_b1b_ok.status_code == 200
    assert r_b1b_ok.json()["clip"]["speaker_id"] == "spk_02"

    # 3. Guest (spk_02) is locked to batch2_a and spk_02
    r_guest = client.get("/api/session", headers={"X-Recorder-Key": spk2_token})
    assert r_guest.status_code == 200
    assert r_guest.json()["role"] == "guest"
    assert r_guest.json()["locked_speaker"] == "spk_02"
    assert r_guest.json()["allowed_slice"] == "batch2_a"
    assert r_guest.json()["share_links"] == {}

    # 4. Guest CANNOT trigger HF dry-run or push
    assert client.post("/api/hf/dry-run", headers={"X-Recorder-Key": spk2_token}).status_code == 403
    assert client.post("/api/hf/push", headers={"X-Recorder-Key": spk2_token}).status_code == 403

    # 5. Guest CANNOT overwrite a Batch #1 clip (gold_001)
    good_wav = _make_wav_bytes(duration_sec=1.8, sample_rate=44_100, channels=1, amplitude=0.3)
    r_forbid = client.post(
        "/api/clips/gold_001",
        headers={"X-Recorder-Key": spk2_token},
        files={"audio": ("gold_001.wav", good_wav, "audio/wav")},
        data={"speaker_id": "spk_01"},
    )
    assert r_forbid.status_code == 403

    # 6. Guest CAN upload to their assigned batch2_a clip, and speaker_id is forced to spk_02
    guest_clips = client.get("/api/clips", headers={"X-Recorder-Key": spk2_token}).json()["clips"]
    assert len(guest_clips) == 35
    guest_clip_id = guest_clips[0]["id"]

    r_upload = client.post(
        f"/api/clips/{guest_clip_id}",
        headers={"X-Recorder-Key": spk2_token},
        files={"audio": (f"{guest_clip_id}.wav", good_wav, "audio/wav")},
        data={"speaker_id": "spoofed_speaker"},
    )
    assert r_upload.status_code == 200
    body = r_upload.json()
    assert body["clip"]["recorded"] is True
    assert body["clip"]["speaker_id"] == "spk_02"
    assert body["clip"]["qc_status"] == "pass"

    # 7. Audio playback endpoint serves the saved WAV with no-store cache header
    r_audio = client.get(f"/api/clips/{guest_clip_id}/audio?key={spk2_token}")
    assert r_audio.status_code == 200
    assert r_audio.headers["cache-control"] == "no-store"
    assert r_audio.content[:4] == b"RIFF"

    # 8. Admin dry-run reflects both guest uploaded clips immediately
    r_dry = client.post("/api/hf/dry-run", headers={"X-Recorder-Key": "adm123"})
    assert r_dry.status_code == 200
    assert r_dry.json()["recorded_count"] == 2
    assert r_dry.json()["by_speaker"] == {"spk_02": 2}
