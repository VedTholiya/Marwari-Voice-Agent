# Marwari Voice Agent · 24 December 2026

## Current work

Primary MI300X roadmap is locked to the six-intent pipeline in [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md): Whisper P1 -> 27B/72B synthetic paired data P2 -> Gemma-3-4B SFT and GRPO (with verifier-scored DPO fallback) P3 -> 72B Judge evaluation P4. Hard cutoff for all paid MI300X runs and Hugging Face verification is **4 January 2027 EOD** due to user travel on 5/6 January ahead of the 7 January credit expiry. Keep [current decisions](docs/decisions.md) as the source of truth when archived plans differ.

- **Hugging Face access (verified 24 Dec):** `Ved-iitm` write token active. Authenticated `HEAD` returned HTTP 200 on `google/gemma-3-4b-it`, `google/gemma-3-27b-it`, `openai/whisper-large-v3-turbo`, `Qwen/Qwen2.5-72B-Instruct`, and `ARTPARK-IISc/Vaani-transcription-part` (`audio/Marwari/test-00000-of-00001.parquet`). Full `ARTPARK-IISc/Vaani` (`audio/Marwari/train-00000-of-00038.parquet`) returned HTTP 403 (optional separate auto-gate).
- **Recording:** Local dry run found 1/100 clips (`gold_001.wav`, 4.331s, 16 kHz mono, QC pass, -24.58 dBFS). Batch #1 has 29 clips remaining (target: 25 Dec by Ved, plus 1 to 2 speakers for Batch #2). Reserve all gold clips strictly for final evaluation.
- **VAANI split & Whisper P1 (`src/data/vaani_clean.py`, `src/asr/train_whisper.py`, `scripts/run_p1_whisper.sh`):** Updated default VAANI split policy to `official` (`train`, `validation`, and one-shot `test` on best checkpoint) so unresolved alphabetic 6th-field filenames from [docs/vaani-audit.md](docs/vaani-audit.md) are never misrepresented as speaker-disjoint (`speaker_disjoint_verified` is strictly `False` when any fallback ID exists). Added per-language (`Marwari` vs `Rajasthani`), per-district, and seen-vs-unseen `referenceImage` evaluation metrics, Marwari-targeted validation checkpoint selection, and separate `official_test_asr_errors.jsonl` export (kept out of P2 noise injection).
- **Gemma SFT:** [sft_gemma.py](src/slm/sft_gemma.py) passes local CPU tests, but has no verified GPU smoke run yet. Added a 5-step ROCm Gemma smoke check to [scripts/setup_mi300x.sh](scripts/setup_mi300x.sh) to run during Phase P0 alongside Whisper before Phase P1.
- **Tooling:** Global Codex CLI installed (`codex-cli 0.180.0`, authenticated via ChatGPT) alongside `claude` (Pro, authenticated) and `agy`. One active editor per file; use Claude primarily for read-only red-team review.

## Verification on Ubuntu

- `env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q -p no:cacheprovider` passed **61/61** offline tests (including new tests for `speaker_disjoint_verified`, `referenceImage` overlap, grouped language/district metrics, and Marwari checkpoint selection). Audio decode fallback test warned about missing `ffmpeg`/`ffprobe` (expected; browser capture sends uncompressed PCM WAV).
- `bash -n scripts/setup_mi300x.sh scripts/run_p1_whisper.sh scripts/record_gold_clips.sh` passed with exit code 0.
- End-to-end CPU smoke tests in `/tmp` passed for both `train_whisper.py` (`full_bf16` + `dryrun`, checkpoint save/reload, one-shot `official_test` eval) and `sft_gemma.py` (`dryrun` LoRA save/reload, finite decreasing loss).
- Live 4-clip streaming check of `load_vaani_splits(..., split_policy="official", load_test=True)` against `ARTPARK-IISc/Vaani-transcription-part` decoded all 6 partitions (`Marwari`/`Rajasthani` x `train`/`validation`/`test`), cleaned Devanagari, and flagged `speaker_disjoint_verified: false` (1 unresolved val clip, 6 unresolved test clips). Local Ubuntu `pyarrow 26.0.1` + `datasets 5.2.0` (`streaming=True`) hit a `PyGILState_Release` abort (`exit 134`) during interpreter shutdown after finishing all data loading; Phase P1 `full_bf16` uses `streaming=False`, and P0 will verify MI300X ROCm image behavior directly.

## Limitations & open items

- Official VAANI speaker separation remains unverified until full `ARTPARK-IISc/Vaani` (`speakerID`) access is accepted and audio-matched; report `speaker_disjoint_verified: false`, district breakdown, and `referenceImage` overlap transparently in P1 results.
- Phase P2 (`src/data/synth_farmer.py`), P3b (`src/slm/rewards.py`, `src/slm/grpo_gemma.py`), and P4 (`src/evals/tools_mock.py`, `src/evals/run_eval_suite.py`) are not written yet.

## Next step

1. Ved finishes Batch #1 (30 gold clips) by 25 Dec and pushes private `Ved-iitm/marwari-farmer-voice-eval-100`.
2. Build and CPU-test `src/evals/tools_mock.py` and `src/data/synth_farmer.py` on 25 Dec, commit/push a clean git branch, and run MI300X Phase P0 (Whisper + Gemma smoke checks) + Phase P1 (full BF16 Whisper) on 26 Dec.
