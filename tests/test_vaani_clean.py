"""Unit tests for VAANI cleaning, AudioDecoder compatibility, and speaker-disjoint splitting."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.data.vaani_clean import (
    clean_and_filter_vaani_rows,
    clean_vaani_transcript,
    extract_audio,
    parse_speaker_id,
    speaker_disjoint_split,
    summarize_split,
)


def test_clean_vaani_transcript_removes_all_vaani_markup():
    raw = "<noise> आंगन के माइन चार लो का पाइप {pipe} -- <pause> [breathing] रोपेड़ा है। </noise>"
    cleaned = clean_vaani_transcript(raw)
    assert cleaned == "आंगन के माइन चार लो का पाइप रोपेड़ा है।"


@pytest.mark.parametrize(
    "bad_text",
    [
        None,
        "",
        "   ",
        "जीरा रो भाव [unintelligible] है",
        "आज [ Unintelligible ] मौसम",
        "कुछ [inaudible] शब्द",
        "<noise> [breathing] {light} </noise>",
        "हा",  # 2 Devanagari codepoints (< min_chars=3)
    ],
)
def test_clean_vaani_transcript_drops_unintelligible_and_empty(bad_text):
    assert clean_vaani_transcript(bad_text) is None


def test_parse_speaker_id_from_real_vaani_filenames():
    p1 = "IISc_VaaniProject_S_Rajasthan_Churu_111812_11711123_Churu-SPECIFIC_00668_0_7172.wav"
    p2 = "/tmp/hf_cache/vaani/IISc_VaaniProject_S_Rajasthan_Nagaur_111858_11573164_Nagaur-SPECIFIC_01527_7315_14760.wav"
    assert parse_speaker_id(p1) == "111812"
    assert parse_speaker_id(p2) == "111858"


def test_parse_speaker_id_fallback_and_strict_mode():
    assert parse_speaker_id(None, fallback_district="Nagaur", fallback_idx=7) == "unknown_Nagaur_7"
    with pytest.raises(ValueError):
        parse_speaker_id("weird_filename.wav", strict=True)


def test_extract_audio_supports_dict_and_datasets4_audio_decoder():
    # 1. Plain dict (datasets < 4.x)
    dict_audio = {
        "array": np.zeros(16000, dtype=np.float64),
        "sampling_rate": 16000,
        "path": "IISc_VaaniProject_S_Rajasthan_Churu_111812_11711123_x.wav",
    }
    wav, sr, path = extract_audio(dict_audio)
    assert wav.dtype == np.float32 and wav.shape == (16000,)
    assert sr == 16000
    assert path.endswith(".wav")

    # 2. torchcodec-style AudioDecoder (NO .get() method!)
    class FakeTorchCodecDecoder:
        def __init__(self):
            self.metadata = SimpleNamespace(
                path="IISc_VaaniProject_S_Rajasthan_Churu_111858_11573164_x.wav"
            )

        def get_all_samples(self):
            # Stereo (2, 8000) to verify mono averaging
            return SimpleNamespace(
                data=np.ones((2, 8000), dtype=np.float32),
                sample_rate=16000,
            )

    decoder = FakeTorchCodecDecoder()
    assert not hasattr(decoder, "get")
    wav2, sr2, path2 = extract_audio(decoder)
    assert wav2.shape == (8000,) and wav2.dtype == np.float32
    assert sr2 == 16000
    assert parse_speaker_id(path2) == "111858"

    # 3. HF datasets 4.x mapping-style AudioDecoder (supports __getitem__, not .get())
    class FakeHFAudioDecoder:
        path = "IISc_VaaniProject_S_Rajasthan_Pali_222999_999111_x.wav"

        def __getitem__(self, key):
            if key == "array":
                return np.zeros(4000, dtype=np.float32)
            if key == "sampling_rate":
                return 16000
            raise KeyError(key)

    wav3, sr3, path3 = extract_audio(FakeHFAudioDecoder())
    assert wav3.shape == (4000,) and sr3 == 16000
    assert parse_speaker_id(path3) == "222999"


def test_extract_audio_supports_live_datasets_decode_false(tmp_path):
    import soundfile as sf
    from datasets import Audio, Dataset

    wav_path = tmp_path / "IISc_VaaniProject_S_Rajasthan_Nagaur_111812_999001_x.wav"
    # Write a 48 kHz 1-second stereo clip to test both mono fold-down and 16 kHz resampling
    stereo_48k = np.ones((48000, 2), dtype=np.float32) * 0.25
    sf.write(str(wav_path), stereo_48k, 48000)

    ds = Dataset.from_list([{"audio": str(wav_path)}]).cast_column("audio", Audio(decode=False))
    wav, sr, path = extract_audio(ds[0]["audio"], target_sr=16_000)
    assert sr == 16_000
    assert wav.dtype == np.float32
    assert abs(len(wav) - 16_000) <= 2
    assert parse_speaker_id(path) == "111812"


def test_clean_and_filter_vaani_rows_filters_duration_and_markup():
    rows = [
        # Valid clip (2.0s)
        {
            "audio": {
                "array": np.zeros(32000, dtype=np.float32),
                "sampling_rate": 16000,
                "path": "IISc_VaaniProject_S_Rajasthan_Churu_111812_1001_x.wav",
            },
            "language": "Marwari",
            "district": "Churu",
            "gender": "Male",
            "transcript": "<noise> कोई पुरानी बिल्डिंग {building} है। </noise>",
        },
        # Too short (0.2s) -> drop
        {
            "audio": {
                "array": np.zeros(3200, dtype=np.float32),
                "sampling_rate": 16000,
                "path": "IISc_VaaniProject_S_Rajasthan_Churu_111812_1002_x.wav",
            },
            "language": "Marwari",
            "district": "Churu",
            "transcript": "नागौर मंडी भाव",
        },
        # Too long (31.0s) -> drop
        {
            "audio": {
                "array": np.zeros(16000 * 31, dtype=np.float32),
                "sampling_rate": 16000,
                "path": "IISc_VaaniProject_S_Rajasthan_Churu_111812_1003_x.wav",
            },
            "language": "Marwari",
            "district": "Churu",
            "transcript": "नागौर मंडी में जीरा रो भाव बताओ",
        },
        # Unintelligible -> drop
        {
            "audio": {
                "array": np.zeros(32000, dtype=np.float32),
                "sampling_rate": 16000,
                "path": "IISc_VaaniProject_S_Rajasthan_Churu_111858_1004_x.wav",
            },
            "language": "Rajasthani",
            "district": "Churu",
            "transcript": "आज [unintelligible] मंडी",
        },
    ]

    cleaned, stats = clean_and_filter_vaani_rows(rows)
    assert len(cleaned) == 1
    assert cleaned[0]["speaker_id"] == "111812"
    assert cleaned[0]["transcript"] == "कोई पुरानी बिल्डिंग है।"
    assert stats["kept"] == 1
    assert stats["dropped_unintelligible"] == 1
    assert stats["dropped_duration"] == 2
    assert stats["unknown_speaker_ids"] == 0


def test_speaker_disjoint_split_zero_leakage_and_balanced_duration():
    # Construct 20 Marwari speakers + 20 Rajasthani speakers with skewed clip counts
    records = []
    for lang in ("Marwari", "Rajasthani"):
        for s in range(20):
            spk_id = f"{lang[:3]}_{s:02d}"
            n_clips = 25 if s == 0 else (10 if s < 5 else 3)
            for c in range(n_clips):
                records.append(
                    {
                        "speaker_id": spk_id,
                        "language": lang,
                        "district": f"dist_{s % 4}",
                        "duration": 5.0,
                        "transcript": f"नमूनो {spk_id} {c}",
                    }
                )

    train, val = speaker_disjoint_split(records, val_ratio=0.10, seed=42)
    summary = summarize_split(train, val)

    assert summary["speaker_overlap"] == 0
    assert summary["train_clips"] + summary["val_clips"] == len(records)
    # Both languages represented in val
    assert "Marwari" in summary["val_languages"]
    assert "Rajasthani" in summary["val_languages"]
    # Duration fraction stays close to target 10% (within reasonable tolerance)
    assert 0.06 <= summary["val_duration_fraction"] <= 0.14

    # Deterministic given same seed
    train2, val2 = speaker_disjoint_split(records, val_ratio=0.10, seed=42)
    assert [r["speaker_id"] for r in val] == [r["speaker_id"] for r in val2]


def test_speaker_disjoint_split_never_splits_multilanguage_speaker():
    # Speaker S_SHARED speaks both Marwari and Rajasthani clips
    records = [
        {"speaker_id": "S_SHARED", "language": "Marwari", "duration": 10.0},
        {"speaker_id": "S_SHARED", "language": "Rajasthani", "duration": 4.0},
        {"speaker_id": "S_M1", "language": "Marwari", "duration": 10.0},
        {"speaker_id": "S_M2", "language": "Marwari", "duration": 10.0},
        {"speaker_id": "S_R1", "language": "Rajasthani", "duration": 10.0},
        {"speaker_id": "S_R2", "language": "Rajasthani", "duration": 10.0},
    ]
    train, val = speaker_disjoint_split(records, val_ratio=0.25, seed=7)
    train_spks = {r["speaker_id"] for r in train}
    val_spks = {r["speaker_id"] for r in val}
    assert not (train_spks & val_spks)


def test_summarize_split_flags_unresolved_fallback_ids_and_reference_image_overlap():
    from src.data.vaani_clean import parse_raw_sixth_field

    alpha_path = "IISc_VaaniProject_S_Rajasthan_Churu_alphaTag_1001_x.wav"
    assert parse_raw_sixth_field(alpha_path) == "alphaTag"
    assert parse_speaker_id(alpha_path, fallback_district="Churu", fallback_idx=3) == "unknown_Churu_3"

    train = [
        {
            "speaker_id": "111812",
            "audio_path": "IISc_VaaniProject_S_Rajasthan_Nagaur_111812_1_x.wav",
            "reference_image": "img_shared.jpg",
            "language": "Marwari",
            "district": "Nagaur",
            "duration": 5.0,
        },
        {
            "speaker_id": "unknown_Churu_0",
            "audio_path": alpha_path,
            "reference_image": "img_train_only.jpg",
            "language": "Marwari",
            "district": "Churu",
            "duration": 4.0,
        },
    ]
    val = [
        {
            "speaker_id": "222999",
            "audio_path": "IISc_VaaniProject_S_Rajasthan_Nagaur_222999_2_x.wav",
            "reference_image": "img_shared.jpg",
            "language": "Marwari",
            "district": "Nagaur",
            "duration": 6.0,
        },
        {
            "speaker_id": "unknown_Churu_9",
            "audio_path": "IISc_VaaniProject_S_Rajasthan_Churu_alphaTag_1002_x.wav",
            "reference_image": "img_val_only.jpg",
            "language": "Marwari",
            "district": "Churu",
            "duration": 3.0,
        },
    ]

    summary = summarize_split(train, val, split_policy="official")
    assert summary["split_policy"] == "official"
    assert summary["speaker_overlap"] == 0
    assert summary["parsed_speaker_overlap"] == 0
    assert summary["train_unresolved_speaker_clips"] == 1
    assert summary["val_unresolved_speaker_clips"] == 1
    # Unresolved fallback placeholders MUST prevent claiming verified speaker separation
    assert summary["speaker_disjoint_verified"] is False
    assert summary["audio_basename_overlap"] == 0
    assert summary["reference_image_overlap_distinct"] == 1
    assert summary["val_clips_with_seen_reference_image"] == 1
    assert summary["val_district_counts"] == {"Churu": 1, "Nagaur": 1}

    # Numeric 6th-field separation alone proves parsed_candidate_ids_disjoint, NOT speaker_disjoint_verified
    # until full-VAANI speakerID provenance is established (docs/vaani-audit.md).
    candidate_summary = summarize_split([train[0]], [val[0]], split_policy="official")
    assert candidate_summary["parsed_candidate_ids_disjoint"] is True
    assert candidate_summary["speaker_disjoint_verified"] is False

    verified_summary = summarize_split(
        [train[0]], [val[0]], split_policy="official", speaker_ids_verified=True
    )
    assert verified_summary["speaker_disjoint_verified"] is True


def test_summarize_split_rejects_empty_and_none_speaker_ids():
    empty_summary = summarize_split([], [], split_policy="official", speaker_ids_verified=True)
    assert empty_summary["parsed_candidate_ids_disjoint"] is False
    assert empty_summary["speaker_disjoint_verified"] is False

    train = [{"speaker_id": None, "audio_path": "a.wav", "duration": 2.0}]
    val = [{"speaker_id": "222999", "audio_path": "b.wav", "duration": 2.0}]
    none_summary = summarize_split(train, val, split_policy="official", speaker_ids_verified=True)
    assert none_summary["train_unresolved_speaker_clips"] == 1
    assert none_summary["parsed_candidate_ids_disjoint"] is False
    assert none_summary["speaker_disjoint_verified"] is False


def test_partition_scoped_fallback_ids_prevent_fake_overlap():
    row_a = {
        "audio": {
            "array": np.zeros(16000, dtype=np.float32),
            "sampling_rate": 16000,
            "path": "IISc_VaaniProject_S_Rajasthan_Churu_alphaTag_1001_x.wav",
        },
        "language": "Marwari",
        "district": "Churu",
        "transcript": "आज नागौर मंडी में जीरा भाव",
    }
    row_b = {
        "audio": {
            "array": np.ones(16000, dtype=np.float32) * 0.1,
            "sampling_rate": 16000,
            "path": "IISc_VaaniProject_S_Rajasthan_Churu_alphaTag_1002_x.wav",
        },
        "language": "Marwari",
        "district": "Churu",
        "transcript": "मेड़ता मंडी में ईसबगोल भाव",
    }
    train_recs, _ = clean_and_filter_vaani_rows([row_a], partition="train")
    val_recs, _ = clean_and_filter_vaani_rows([row_b], partition="validation")
    assert train_recs[0]["speaker_id"] == "unknown_train_Churu_0"
    assert val_recs[0]["speaker_id"] == "unknown_validation_Churu_0"

    summary = summarize_split(train_recs, val_recs, split_policy="official")
    assert summary["speaker_overlap"] == 0
    assert summary["audio_hash_overlap"] == 0


def test_clean_and_filter_handles_malformed_transcript_empty_bytes_and_nonfinite_audio(tmp_path):
    import soundfile as sf

    wav_path = tmp_path / "IISc_VaaniProject_S_Rajasthan_Nagaur_111812_1001_x.wav"
    sf.write(str(wav_path), np.ones(16000, dtype=np.float32) * 0.2, 16000)

    # Empty bytes should fall back to valid file path
    wav, sr, path = extract_audio({"bytes": b"", "path": str(wav_path)}, target_sr=16_000)
    assert sr == 16_000 and len(wav) == 16_000 and path == str(wav_path)

    nan_wav = np.zeros(16000, dtype=np.float32)
    nan_wav[100] = np.nan
    rows = [
        {
            "audio": {"array": np.ones(16000, dtype=np.float32) * 0.3, "sampling_rate": 16000, "path": "a.wav"},
            "transcript": 12345,  # truthy non-string should not crash regex
        },
        {
            "audio": {"array": nan_wav, "sampling_rate": 16000, "path": "b.wav"},
            "transcript": "नागौर मंडी भाव",
        },
        {
            "audio": {"bytes": b"", "path": str(wav_path)},
            "language": "Marwari",
            "district": "Nagaur",
            "transcript": "नागौर मंडी भाव",
        },
    ]
    cleaned, stats = clean_and_filter_vaani_rows(rows, partition="train")
    assert len(cleaned) == 1
    assert stats["dropped_empty_or_short"] == 1
    assert stats["dropped_nonfinite_audio"] == 1
    assert cleaned[0]["audio_sha256"]

    # Renamed duplicate waveform must be caught via audio_hash_overlap
    dup_rec = dict(cleaned[0])
    dup_rec["audio_path"] = "IISc_VaaniProject_S_Rajasthan_Nagaur_222999_9999_renamed.wav"
    dup_rec["speaker_id"] = "222999"
    summary = summarize_split(cleaned, [dup_rec], split_policy="official")
    assert summary["audio_basename_overlap"] == 0
    assert summary["audio_hash_overlap"] == 1
