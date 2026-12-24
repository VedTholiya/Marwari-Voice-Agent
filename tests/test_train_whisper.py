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


def test_microbatch_window_size_handles_partial_final_accumulation_window():
    from src.asr.train_whisper import _microbatch_window_size

    # 5 batches with grad_accum=4 -> first 4 batches share window=4, 5th batch has window=1
    sizes = [_microbatch_window_size(i, total_batches=5, grad_accum=4) for i in range(1, 6)]
    assert sizes == [4, 4, 4, 4, 1]


def test_official_split_rejects_validation_test_basename_and_audio_hash_overlap(monkeypatch):
    from src.asr import train_whisper as tw
    from src.data.vaani_clean import clean_and_filter_vaani_rows

    def _make_part(path: str, val: float, partition: str):
        recs, stats = clean_and_filter_vaani_rows(
            [
                {
                    "audio": {
                        "array": np.full(16000, val, dtype=np.float32),
                        "sampling_rate": 16000,
                        "path": path,
                    },
                    "language": "Marwari",
                    "district": "Nagaur",
                    "transcript": "नागौर मंडी भाव",
                }
            ],
            partition=partition,
        )
        return recs, stats

    # Identical decoded audio waveform in validation and test under DIFFERENT filenames must fail!
    parts = {
        "train": _make_part("IISc_VaaniProject_S_Rajasthan_Nagaur_111001_1_x.wav", 0.1, "train"),
        "validation": _make_part("IISc_VaaniProject_S_Rajasthan_Nagaur_111002_2_x.wav", 0.2, "validation"),
        "test": _make_part("IISc_VaaniProject_S_Rajasthan_Nagaur_111003_3_renamed.wav", 0.2, "test"),
    }
    monkeypatch.setattr(tw, "_load_vaani_partition", lambda **kw: parts[kw["split_name"]])

    import pytest

    with pytest.raises(RuntimeError, match="validation and test"):
        tw.load_vaani_splits(
            subsets=("Marwari",),
            split_policy="official",
            load_test=True,
        )


def test_hub_write_probe_rejects_public_repo_and_push_verifies_missing_or_remote_files(tmp_path):
    import pytest
    from src.asr.train_whisper import push_artifacts_to_hub, verify_hub_write_access

    class FakePublicApi:
        def repo_info(self, repo_id, repo_type="model"):
            return SimpleNamespace(private=False)

    with pytest.raises(RuntimeError, match="public"):
        verify_hub_write_access("Ved-iitm/already-public", private=True, api=FakePublicApi())

    class FakePrivateApi:
        def __init__(self, drop_remote_file=None):
            self.files = set()
            self.drop_remote_file = drop_remote_file

        def repo_info(self, repo_id, repo_type="model"):
            return SimpleNamespace(private=True)

        def create_repo(self, repo_id, repo_type="model", private=True, exist_ok=True):
            return None

        def upload_folder(self, folder_path, repo_id, repo_type="model", commit_message=""):
            for p in tmp_path.joinpath("ckpt").iterdir():
                if p.name != self.drop_remote_file:
                    self.files.add(p.name)

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type="model", commit_message=""):
            if path_in_repo != self.drop_remote_file:
                self.files.add(path_in_repo)

        def list_repo_files(self, repo_id, repo_type="model"):
            return sorted(self.files)

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(b"fake-weights")
    present_file = tmp_path / "eval_metrics.json"
    present_file.write_text("{}", encoding="utf-8")
    missing_file = tmp_path / "official_test_asr_errors.jsonl"

    # Missing local artifact must raise FileNotFoundError instead of silently skipping
    with pytest.raises(FileNotFoundError):
        push_artifacts_to_hub(
            ckpt_dir, [present_file, missing_file], "Ved-iitm/priv-repo", private=True, api=FakePrivateApi()
        )

    # Missing remote artifact after upload must fail verification
    with pytest.raises(RuntimeError, match="remote verification"):
        push_artifacts_to_hub(
            ckpt_dir,
            [present_file],
            "Ved-iitm/priv-repo",
            private=True,
            api=FakePrivateApi(drop_remote_file="artifacts/eval_metrics.json"),
        )

    # Missing remote weights file must ALSO fail verification (not just config.json!)
    with pytest.raises(RuntimeError, match="remote verification"):
        push_artifacts_to_hub(
            ckpt_dir,
            [present_file],
            "Ved-iitm/priv-repo",
            private=True,
            api=FakePrivateApi(drop_remote_file="model.safetensors"),
        )

    # Failing-open 404 on post-create privacy check must raise RuntimeError
    class FakeFailOpenApi(FakePrivateApi):
        def repo_info(self, repo_id, repo_type="model"):
            class RepositoryNotFoundError(Exception):
                pass
            raise RepositoryNotFoundError("not found")

    with pytest.raises(RuntimeError, match="confirm private"):
        verify_hub_write_access("Ved-iitm/missing-after-create", private=True, api=FakeFailOpenApi())

    # Valid upload + remote verification passes cleanly when weights + config + artifacts exist
    ok_api = FakePrivateApi()
    verify_hub_write_access("Ved-iitm/priv-repo", private=True, api=ok_api)
    assert "artifacts/_write_probe.json" in ok_api.files
    push_artifacts_to_hub(ckpt_dir, [present_file], "Ved-iitm/priv-repo", private=True, api=ok_api)
    assert "artifacts/eval_metrics.json" in ok_api.files
    assert "model.safetensors" in ok_api.files


def test_atomic_checkpoint_replace_preserves_existing_on_save_failure(tmp_path):
    import pytest
    from src.asr.train_whisper import _atomic_save_dir

    best_dir = tmp_path / "best_checkpoint"
    best_dir.mkdir()
    (best_dir / "config.json").write_text('{"epoch": 1}', encoding="utf-8")

    def _boom(staging_dir):
        (staging_dir / "partial.bin").write_bytes(b"half")
        raise OSError("No space left on device")

    with pytest.raises(OSError, match="No space left"):
        _atomic_save_dir(best_dir, _boom)

    # Original valid checkpoint must survive intact!
    assert (best_dir / "config.json").read_text(encoding="utf-8") == '{"epoch": 1}'


def test_whisper_data_audit_only_writes_split_summary_without_loading_model(tmp_path, monkeypatch):
    from src.asr import train_whisper as tw

    def _forbid(*a, **kw):
        raise AssertionError("Model/processor must not load in --data-audit-only mode")

    monkeypatch.setattr(tw, "build_whisper_model", _forbid)
    args = tw.parse_args(
        [
            "--source",
            "synthetic",
            "--data-audit-only",
            "--output-dir",
            str(tmp_path),
        ]
    )
    summary = tw.train_whisper(args)
    assert summary["train_clips"] > 0 and summary["val_clips"] > 0
    assert (tmp_path / "split_summary.json").exists()


def test_whisper_arg_validation_and_jsonl_provenance(tmp_path):
    import pytest
    from src.asr.train_whisper import parse_args, tag_error_records, validate_whisper_args

    bad_epochs = parse_args(["--epochs", "0"])
    with pytest.raises(ValueError, match="epochs"):
        validate_whisper_args(bad_epochs)

    bad_eval_test = parse_args(["--split-policy", "speaker_disjoint", "--eval-test"])
    with pytest.raises(ValueError, match="eval-test"):
        validate_whisper_args(bad_eval_test)

    val_tagged = tag_error_records([{"clean_ref": "अ", "whisper_hyp": "अ"}], partition="validation")
    test_tagged = tag_error_records([{"clean_ref": "ब", "whisper_hyp": "ब"}], partition="official_test")
    assert val_tagged[0]["partition"] == "validation" and val_tagged[0]["allow_p2_noise"] is True
    assert test_tagged[0]["partition"] == "official_test" and test_tagged[0]["allow_p2_noise"] is False


def test_train_whisper_end_to_end_replaces_stale_checkpoint_and_writes_provenance(tmp_path, monkeypatch):
    import json
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from src.asr import train_whisper as tw

    class _SavableDummyProcessor(_DummyProcessor):
        def save_pretrained(self, save_dir):
            from pathlib import Path
            Path(save_dir).joinpath("preprocessor_config.json").write_text("{}", encoding="utf-8")

        @property
        def tokenizer(self):
            return self._tok

        @tokenizer.setter
        def tokenizer(self, val):
            self._tok = val

        def __init__(self):
            super().__init__()
            self._tok.convert_tokens_to_ids = lambda tok: 50258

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
    tiny_src = tmp_path / "tiny_whisper_base"
    WhisperForConditionalGeneration(cfg).save_pretrained(tiny_src)

    # Plant a stale checkpoint file in output_dir/best_checkpoint before running
    stale_dir = tmp_path / "best_checkpoint"
    stale_dir.mkdir(parents=True)
    stale_marker = stale_dir / "stale_from_old_run.txt"
    stale_marker.write_text("stale", encoding="utf-8")

    monkeypatch.setattr(AutoProcessor, "from_pretrained", classmethod(lambda cls, *a, **kw: _SavableDummyProcessor()))
    monkeypatch.setattr(
        AutoModelForSpeechSeq2Seq,
        "from_pretrained",
        classmethod(lambda cls, path, *a, **kw: WhisperForConditionalGeneration.from_pretrained(path)),
    )

    args = tw.parse_args(
        [
            "--mode",
            "full_bf16",
            "--source",
            "synthetic",
            "--model-id",
            str(tiny_src),
            "--max-steps",
            "3",
            "--batch-size",
            "2",
            "--eval-batch-size",
            "2",
            "--grad-accum",
            "2",
            "--max-new-tokens",
            "8",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
        ]
    )
    payload = tw.train_whisper(args)
    assert payload["global_opt_steps"] == 3
    assert payload["improved_over_baseline"] is not None
    assert not stale_marker.exists()
    assert (stale_dir / "config.json").exists()

    val_lines = (tmp_path / "heldout_val_asr_errors.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(val_lines) > 0
    first_rec = json.loads(val_lines[0])
    assert first_rec["partition"] == "validation"
    assert first_rec["allow_p2_noise"] is True
