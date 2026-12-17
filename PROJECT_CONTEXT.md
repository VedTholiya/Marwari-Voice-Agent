# PROJECT_CONTEXT.md — Marwari Farmer Voice Agent & ASR-Robust Distilled SLM

> **Handoff Date:** December 17, 2026
> **Owner:** MTech Student (Starting 2nd Sem in Jan 2027 · GitHub: `VedTholiya` · Hugging Face: `Ved-iitm`)
> **Hard Compute Deadline:** **\$100 AMD Developer Cloud credits** (`AMD Instinct MI300X`, 192 GB HBM3 @ **\$1.99/hr** = **50.25 GPU-hours**) expire **January 7, 2027** (21 days remaining · **\$0.00 spent so far**).
> **Follow-on Hardware:** Expected access to **1–2× NVIDIA A100 (80 GB)** during 2nd semester (Jan–May 2027).

---

## 1. Project Goal & Strategic Context

### Working Research Title
**Hear the Dialect, Fix the Error: ASR-Error-Robust Small Language Models via Verifiable-Reward Post-Training for Low-Resource Indic Voice Agents**

### Dual Objective
1. **3rd-Sem Placements / 6-Month Research Intern & Applied Scientist Recruiting (Aug–Dec 2027):** Build a differentiated portfolio centered on **Voice Agents + Small Language Models (SLMs) + AI Evaluations (AI Evals)** targeting roles such as Amazon Applied Scientist, Google DeepMind, MSR India, Sarvam AI, and AMD/NVIDIA.
2. **4th-Sem MTech Thesis & Publishable Paper (Jan–May 2028):** Produce controlled ablations, open Hugging Face checkpoints/datasets, a 100-clip human-recorded Marwari benchmark, and a draft aimed at INTERSPEECH / EMNLP / ACL Findings / Indic NLP workshops.

### Core Research Hypothesis
Low-resource Indic voice agents fail primarily because ASR mangles dialectal words, district/crop entities, and numerals (we already measured **58.38% WER** zero-shot on real Marwari speech), and untuned 3B–4B SLMs hallucinate or emit broken tool-call JSON on noisy Devanagari transcripts.
By (1) fine-tuning ASR on real Rajasthani + Marwari speech, (2) distilling a 4B SLM from a 27B–72B teacher over **real held-out ASR error distributions**, and (3) post-training with **GRPO using 4 deterministic Python verifiable rewards**, a fast 4B SLM can match much larger models on noisy Marwari voice queries at a fraction of the latency and VRAM.

### Non-Negotiable Working Rule: "Zero Black Boxes"
- Owner's PyTorch level: ~5–6/10; new to end-to-end Hugging Face / `vLLM` / `TRL` / `GRPO`.
- **Rule:** Never ship library magic the owner cannot derive or explain from first principles in an Applied Scientist interview. Before running any new training abstraction (`TRL`, `vLLM`, `GRPO`), understand the exact tensor shapes, loss masking, and math, and smoke-test locally/on free Colab before spending MI300X credits.

---

## 2. Locked Technical & Architectural Decisions

### System Architecture (Two Separate Flows)
1. **Offline Training & Eval Factory (MI300X, Dec 20 → Jan 6):**
   `VAANI 21.1h Audio` → Clean + Speaker-Disjoint Split → `Fine-Tune Whisper-v3-turbo (Full BF16)` → `Real Held-Out ASR Error Pairs` + `27B/72B Teacher via vLLM` → `4k–5k Paired Clean & Noisy-ASR Farmer Dataset` → `Gemma-3-4B-IT (Clean-SFT vs Noisy-SFT vs Noisy-SFT+GRPO)` → `3-Layer Eval Suite on Untouched 100-Clip Gold Set`.
2. **Live Farmer Voice Agent (Runtime Demo):**
   `16 kHz Marwari Audio` → `Fine-Tuned Whisper-v3-turbo (809M)` → `Noisy Devanagari Transcript` → `SFT+GRPO Gemma-3-4B-IT` → `<tool_call>{JSON}</tool_call>` → `Deterministic Agri Lookup Tools` → `<reply>Concise Marwari/Hindi (<40 words, no markdown)</reply>` → `Off-the-Shelf TTS` → `Gradio Web Demo`.

### Target Domain & Intents
Narrow, high-signal rural Rajasthan farmer assistant with **6 intents**:
- `mandi_price` (crop rates, MSP, comparisons across Nagaur/Merta/Jodhpur/Bikaner/etc.)
- `weather_forecast` (rain, frost/पाळो, heatwave/लू, hail/ओळा, wind alerts)
- `govt_scheme` (PM-KISAN, PMFBY crop insurance, Rajasthan Tarbandi, PM-KUSUM solar pumps, KCC, Diggi subsidy)
- `crop_advisory` (blight/चरमा रोग, aphids/चेपा, sowing, irrigation, fertilizer)
- `clarify` (ambiguous queries missing crop/mandi/district/scheme → must ask a clarifying question)
- `out_of_scope` (cricket, trains, medical advice, OTP/banking → must politely refuse)

### Model Stack (All Choices Empirically Justified)

| Role | Model | Size | Why This Exact Pick |
|---|---|---:|---|
| **ASR** | `openai/whisper-large-v3-turbo` | 809M | Runs cleanly on PyTorch + AMD ROCm (unlike NVIDIA NeMo). Forced `<\|hi\|>` token achieved **100.00% Devanagari Script Fidelity**. |
| **Student SLM (Primary)** | `google/gemma-3-4b-it` | 4.3B | 262,144-token SentencePiece vocab verified **~2.8–3.2× fewer Devanagari tokens** than `Qwen3-4B` (`16` vs `46` tokens on Marwari; zero UTF-8 byte splits → ~3× lower voice latency). |
| **Teacher (Fluency)** | `google/gemma-3-27b-it` | 27B | Fits in BF16 (~66 GB) on MI300X; superior Devanagari/Marwari phrasing for generating natural farmer replies. |
| **Teacher & Cross-Family Judge** | `Qwen/Qwen2.5-72B-Instruct` | 72B | **MI300X 192 GB superpower:** runs in BF16 (~164 GB) on **1 GPU** via `vLLM` (impossible on 1× 80 GB A100). Judging Gemma-4B with Qwen-72B eliminates same-family self-preference bias. |
| **TTS (Demo Only)** | `edge-tts` or `ai4bharat/indic-parler-tts` | — | Off-the-shelf only; **\$0 MI300X credits** spent training TTS. |
| **2nd-Sem Paper Baselines** | `Qwen/Qwen3-4B`, `Llama-3.2-3B-Instruct`, `ARTPARK-IISc/SraVaani-1.0` | 3–4B / 600M | Reserved for 2nd-sem college A100s to run cross-family tokenizer-vs-robustness ablations and multi-seed error bars. |

### SLM Post-Training Recipe & 4 Verifiable GRPO Rewards
Train and compare a **4-row ablation table** on `google/gemma-3-4b-it` (plus 72B Teacher upper bound):
1. **Zero-shot Base** (`Gemma-3-4B-IT`)
2. **Clean-Text SFT** (loss-masked assistant-only SFT on clean transcripts)
3. **Noisy-ASR SFT** (loss-masked assistant-only SFT on real-ASR-noise transcripts)
4. **Noisy-ASR SFT + GRPO** (group size $G = 8$, KL penalty $\beta$ to SFT ref, no critic network) using 4 plain-Python rewards:
   - `r_schema` (+0.25): valid `<tool_call>{JSON}</tool_call>` + `<reply>...</reply>` format & intent name.
   - `r_slots` (+0.35): normalized `crop` / `mandi` / `district` / `scheme` slots recovered despite ASR corruption.
   - `r_grounded` (+0.25): zero hallucinated numbers/prices/facts outside tool output.
   - `r_voice_style` (+0.15): concise spoken Devanagari (<40 words, no markdown bullets/asterisks).
   - *Clean fallback:* If online GRPO proves unstable on ROCm, switch to **DPO** (`TRL.DPOTrainer`) using the exact same 4 verifiers to score and select `(chosen, rejected)` pairs from $G$ rollouts.

### 4 Datasets & Strict Zero-Leakage Boundaries
1. **VAANI Transcribed Speech (`ARTPARK-IISc/Vaani-transcription-part`):** **21.1 hours** (`Marwari` 9.03h + `Rajasthani` 12.06h). Used ONLY for Whisper ASR fine-tuning and extracting held-out ASR error patterns. Split strictly **speaker-disjoint** by `speaker_id`.
2. **Held-Out Real-ASR Error Corpus (derived in P1):** Out-of-fold / validation `(clean_ref, whisper_hyp)` pairs from fine-tuned Whisper. Feeds P2 noise generation.
3. **Synthetic Farmer SFT + GRPO Dataset (generated in P2):** 4,000–5,000 farmer queries (`clean` + `noisy_asr` → `<tool_call>` + `<reply>`) plus 500 held-out synthetic test examples. Zero prompt/entity overlap with Gold Set.
4. **Gold Marwari Farmer Benchmark (100 Human-Recorded Clips):** 100 prompts across 6 intents (`mandi_price` 30, `weather_forecast` 20, `govt_scheme` 25, `crop_advisory` 15, `clarify` 5, `out_of_scope` 5), recorded by 2–3 real speakers on phone mics. **NEVER trained on** — used strictly for P4 final evaluation and Cohen's $\kappa$ LLM-as-Judge calibration.

### 3-Layer Evaluation Suite (CS329Z-Style)
- **Layer 1 (ASR Diagnostics):** Micro-averaged **WER**, **CER**, **Script Fidelity Rate (SFR)**, and **Domain-Entity Error Rate (DEER)** on crops, mandis, schemes, and numerals.
- **Layer 2 (SLM & Agent Robustness):** Clean-text vs Real-Noisy-ASR Task Success, ASR-Noise Drop ($\Delta$), Valid Tool JSON %, Domain Slot F1, Groundedness (0 hallucinations), Clarify/Refusal accuracy, and **70B LLM-as-Judge calibrated against 100 human grades (Cohen's $\kappa$)**.
- **Layer 3 (Systems / Deployment):** Median latency (ms), tokens/sec, and VRAM cost vs 72B Teacher / API.

---

## 3. Current Progress & Verified Results (As of Dec 17, 2026)

**MI300X spend so far:** **\$0.00 / \$100.00** (all validation completed on free Google Colab).

### Completed & Verified Work
1. **Module 1 — Tokenization & `-100` Label Masking (Verified on Colab CPU):**
   - Verified Devanagari token fertility (`tokens/word` and `chars/token`) across 6 buckets:

     | Bucket | `gemma-3-4b-it` (262k) | `Qwen3-4B` (151k) |
     |---|---|---|
     | English | `1.36 t/w (3.61 c/t)` | `1.40 t/w (3.49 c/t)` |
     | Hindi | `1.36 t/w (2.81 c/t)` | `4.34 t/w (0.88 c/t)` |
     | Marwari_Rajasthani | `1.58 t/w (2.38 c/t)` | `4.34 t/w (0.87 c/t)` |
     | Noisy_ASR_Marwari | `1.33 t/w (2.44 c/t)` | `3.76 t/w (0.87 c/t)` |
     | VAANI_Marwari | `1.67 t/w (2.45 c/t)` | `4.06 t/w (1.01 c/t)` |
     | VAANI_Rajasthani | `1.77 t/w (2.52 c/t)` | `4.16 t/w (1.07 c/t)` |

   - Single Marwari query (`आज नागौर मंडी में जीरा रो भाव कांई चाल रह्यो है?`): **16 tokens** on `Gemma-3-4B-IT` vs **46 tokens** on `Qwen3-4B` (heavy UTF-8 byte splits).
   - Hand-built assistant-only `-100` label masking on `Gemma-3-4B-IT`: verified exact boundary at `idx 89 ('\n') → 90 ('<')`, batch `(2, 154)`, and mathematically proved `Max |grad| on masked positions = 0.00000000` vs `Min |grad| on targets = 0.00811531`.
   - Established metric discipline: report **`chars/token`** & **parallel tokens/sentence** (not `t/w` alone) and **Bits Per Byte (BPB)** (never raw token-PPL across different tokenizers).

2. **Module 2 — LoRA & Mixed-Precision VRAM Math (Verified on Colab T4):**
   - Coded `LoRALinear(4096→4096, r=16, alpha=32)` from scratch (`0.78%` trainable params, step-0 diff `0.00000000`, `base.weight.grad is None`, step-0 `A.grad = 0` and `B.grad = 0.01475`).
   - Verified BF16 + FP32 AdamW memory table:
     - `Whisper-v3-turbo (Full BF16 FT)`: **19.0 GB** (MI300X/A100)
     - `Gemma-3-4B (BF16 LoRA r=32)`: **17.8 GB** (MI300X/A100)
     - `Gemma-3-4B (Full BF16 FT)`: **80.8 GB** (MI300X only)
     - `Gemma-3-4B (GRPO G=8 + ref BF16)`: **35.8 GB** (MI300X/A100)
     - `Gemma-3-27B Teacher (BF16)`: **66.0 GB** (MI300X/A100)
     - `Qwen2.5-72B Teacher/Judge (BF16)`: **164.0 GB** (MI300X only)

3. **Module 3 — Zero-Shot Whisper Baseline on 25 Real VAANI Marwari Clips (Verified on Colab T4):**
   - `openai/whisper-large-v3-turbo` forced with `[(1, 50276, '<|hi|>'), (2, 50360, '<|transcribe|>'), (3, 50364, '<|notimestamps|>')]`:
     - **WER: `58.38%`** (`S=264, D=60, I=14`, `ref_words=579` → **78% phonetic substitutions**)
     - **CER: `39.54%`**
     - **SFR: `100.00%`**
   - Real observed failures: `पांच दस → पांस देश`, `माइन → माइनस`, `बांध → बांद`, `बिल्डिंग → विल्डिंग`, `कुर्सी → उडशी`.

4. **Module 4 — Whisper Fine-Tuning Dry Run & HF Upload (Verified on Colab T4):**
   - Streamed 80 VAANI clips (40 Marwari + 40 Rajasthani): kept **69/80 (86.3%)**, dropped 11 `[unintelligible]`.
   - Ran 5-step LoRA smoke test (`r=16`, `6.55M / 815.4M` = `0.80%` trainable): loss `0.8384 → 0.5664` at `1.82 GB` VRAM.
   - Verified HF Hub Write push to `https://huggingface.co/Ved-iitm/whisper-marwari-dryrun-test`.

5. **100-Clip Marwari Gold Eval Kit (Authored, Ready to Record):**
   - Generated all 100 structured prompts (`marwari_gold_100_prompts.jsonl`), human-readable recording sheet (`gold_eval_recording_sheet.md`), and HF uploader (`pack_gold_dataset.py`).

### Critical Production Gotchas Already Caught (Do NOT Re-Introduce!)
1. **VAANI transcript markup poisoning:** Raw VAANI transcripts contain `{english_gloss}` (`{building}`, `{light}`, `{pipe}`, `{moter}`), `<noise>`, `<talking>`, `<pause>`, `<horn></horn>`, `[breathing]`, `[unintelligible]`, and `--`. Always strip `<...>`, `[...]`, `{...}`, `--` and **drop clips containing `[unintelligible]` / `[inaudible]`**.
2. **Hidden Speaker IDs in VAANI filenames:** Columns are `['audio', 'language', 'gender', 'state', 'district', 'transcript', 'referenceImage']` (no `speaker_id` column), AND rows are grouped sequentially by district & speaker. Extract `speaker_id = audio_path.split("_")[5]` from filenames like `IISc_VaaniProject_S_Rajasthan_Churu_111812_11711123_...wav` to enforce **100% speaker-disjoint train/val splits**.
3. **`datasets >= 4.x` `AudioDecoder` breaking change:** `row["audio"]` is a `torchcodec.AudioDecoder`, NOT a plain `dict` (calling `.get("path")` raises `AttributeError`). Always use a helper checking `isinstance(obj, dict)` vs `getattr(obj, "path", None)` / `obj["array"]` / `obj["sampling_rate"]`.
4. **Whisper Devanagari truncation:** Whisper uses byte-level BPE on Devanagari (~3–4 tokens/word), so `max_new_tokens=96` clipped valid 15s Marwari sentences mid-word. Always decode with **`max_new_tokens=224`**.
5. **Chat-template & masking traps:** Always encode `apply_chat_template` output with `add_special_tokens=False`; pass `enable_thinking=False` for Qwen3; assert `full_ids[:len(prompt_ids)] == prompt_ids`; keep `<end_of_turn>` unmasked; never add custom special tokens for `<tool_call>`.
6. **AMD ROCm / MI300X discipline:** PyTorch uses the `torch.cuda` API via HIP on ROCm. Use **native BF16** (avoid `bitsandbytes` 4-bit QLoRA issues and NVIDIA-only `NeMo`/`TensorRT`).

---

## 4. Tech Stack & Local Ubuntu Setup

### Existing Codebase Files to Copy to Your Ubuntu Machine
Currently created in this workspace (`/home/antigravity/marwari-voice-slm/`):
- `eval_asr.py` — Zero-dependency Layer-1 evaluator (`normalize_devanagari`, `levenshtein_ops`, `script_fidelity_rate`, `evaluate_asr` with WER, CER, SFR, DEER; unit-tested).
- `module1_hf_foundations.py` & `module1_hf_foundations.ipynb` — VAANI streaming, fertility comparison, `-100` label masking & gradient check.
- `module2_3_lora_and_whisper.ipynb` — Hand-built `LoRALinear`, VRAM estimator, Whisper Log-Mel + 25-clip zero-shot baseline.
- `module4_whisper_dryrun.ipynb` — Clean VAANI pipeline, `extract_audio()`, `WhisperDataCollator`, 5-step smoke test, HF Hub upload test.
- `marwari_gold_eval_kit/marwari_gold_100_prompts.jsonl` — 100 structured Marwari farmer prompts + `expected_slots` + `domain_entities`.
- `marwari_gold_eval_kit/pack_gold_dataset.py` — Packs recorded `.wav`/`.m4a` clips into a 16 kHz HF Audio Dataset and pushes to `Ved-iitm/...`.

### Recommended Local Ubuntu Directory Layout
```text
marwari-voice-slm/
├── PROJECT_CONTEXT.md          # This handoff document
├── requirements.txt            # Pinned Python dependencies
├── .env                        # HF_TOKEN (gitignored — NEVER commit!)
├── src/
│   ├── data/
│   │   ├── vaani_clean.py      # Cleaner + AudioDecoder helper + speaker-disjoint split
│   │   └── synth_farmer.py     # Phase P2: vLLM 27B/72B teacher + real-ASR noise injection
│   ├── asr/
│   │   ├── eval_asr.py         # Layer-1 WER / CER / SFR / DEER
│   │   └── train_whisper.py    # Phase P1: Full BF16 Whisper-v3-turbo on MI300X
│   ├── slm/
│   │   ├── sft_gemma.py        # Phase P3a: Clean-SFT & Noisy-ASR-SFT (Gemma-3-4B-IT)
│   │   ├── rewards.py          # 4 deterministic Python verifiable rewards + unit tests
│   │   └── grpo_gemma.py       # Phase P3b: GRPO (w/ DPO fallback)
│   ├── evals/
│   │   ├── run_eval_suite.py   # Phase P4: 3-layer eval + Qwen-72B judge + Cohen's kappa
│   │   └── tools_mock.py       # Deterministic mandi/weather/scheme tool simulator
│   └── demo/
│       └── app_gradio.py       # End-to-end voice demo (Whisper -> Gemma-4B -> TTS)
├── scripts/
│   ├── setup_mi300x.sh         # Phase P0: ROCm env check + auto-shutdown guard
│   └── run_p1_whisper.sh       # Trains + evaluates + pushes to HF Hub
├── marwari_gold_eval_kit/
│   ├── marwari_gold_100_prompts.jsonl
│   ├── pack_gold_dataset.py
│   └── audio/                  # gold_001.wav .. gold_100.wav (gitignored or HF-hosted)
└── notebooks/                  # Modules 1–4 dry runs
```

### Ubuntu Local Machine Bootstrap Commands (Ubuntu 22.04 / 24.04)
```bash
# 1. System audio & git tools
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip ffmpeg libsndfile1 git git-lfs
git lfs install

# 2. Project virtual environment (CPU local dev; on MI300X use AMD's preinstalled ROCm PyTorch/vLLM image)
mkdir -p ~/marwari-voice-slm && cd ~/marwari-voice-slm
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# 3. Core local dev & data/eval stack
pip install torch transformers datasets peft accelerate trl soundfile librosa huggingface_hub gradio edge-tts pytest python-dotenv

# 4. Authenticate Hugging Face (use Write token; never hardcode in git!)
hf auth login
# Required gated repo access (already approved on Ved-iitm):
#   - ARTPARK-IISc/Vaani-transcription-part
#   - google/gemma-3-4b-it
# Also request access before Dec 23:
#   - google/gemma-3-27b-it
```

### MI300X Droplet Stack (AMD Developer Cloud, Ubuntu + ROCm)
- Boot AMD's pre-built **ROCm PyTorch / vLLM** Ubuntu image (do not reinstall CUDA PyTorch!).
- Verify `python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"`.
- Always wrap jobs with auto-upload + timer reminders so the droplet is **destroyed immediately** after pushing artifacts to `Ved-iitm/*` on Hugging Face Hub.

---

## 5. MI300X Compute Budget & Execution Calendar (Dec 17 → Jan 7)

| Phase | Dates | Hardware | GPU-Hrs | Est. Cost | Deliverable Pushed Off-Instance |
|---|---|---|---:|---:|---|
| **Prep (Now)** | **Dec 17–19** | Ubuntu CPU + Free Colab T4 | 0 h | **\$0** | `Gemma-3-4B` SFT Colab dry run; **30–100 recorded Marwari gold clips**; production `train_whisper.py` + `setup_mi300x.sh` tested. |
| **P0** | **Dec 20** | MI300X (192 GB) | 2 h | \$4 | ROCm PyTorch + `vLLM` + `trl` verified; 5-min smoke test passed; droplet stopped. |
| **P1** | **Dec 21–22** | MI300X (192 GB) | 10 h | \$20 | Full BF16 `Ved-iitm/whisper-v3-turbo-marwari-vaani` (21.1h speaker-disjoint VAANI) + held-out **real ASR error corpus** + Layer-1 WER/CER/SFR report. |
| **P2** | **Dec 23–25** | MI300X (192 GB) | 6 h | \$12 | `vLLM` BF16 teacher (`Gemma-3-27B` / `Qwen2.5-72B`) generates 4k–5k paired Clean + Real-Noisy-ASR farmer dialogues → pushed to HF Hub. |
| **Pause (Mod 5)** | **Dec 26–27** | Ubuntu CPU + Colab | 0 h | **\$0** | GRPO math mastered; `rewards.py` (4 verifiable rewards) + `tools_mock.py` unit-tested with `pytest`; GRPO/DPO dry-run verified. |
| **P3a** | **Dec 28–29** | MI300X (192 GB) | 6 h | \$12 | Train & push Ablations #1 (**Clean-Text SFT**) and #2 (**Noisy-ASR SFT**) on `Gemma-3-4B-IT`. |
| **P3b** | **Dec 30–Jan 2** | MI300X (192 GB) | 10 h | \$20 | Train & push Ablation #3 (**Noisy-ASR SFT + GRPO**; DPO fallback ready; inspect 10 raw generations every 100 steps). |
| **P4** | **Jan 3–4** | MI300X (192 GB) | 6 h | \$12 | Full 3-layer eval sweep across all 5 models on 100 gold clips + 500 synthetic test items + `Qwen2.5-72B` judge (Cohen's $\kappa$) + latency profiling. |
| **Buffer** | **Jan 5–6** | MI300X (192 GB) | 8–10 h | \$16–20 | Bonus ablation (DPO vs GRPO or `Qwen3-4B`) + final check that **100% of weights/data/logs are off-instance 24h before Jan 7 expiry**. |
| **2nd Sem** | **Jan–May 2027** | College **1–2× A100 (80 GB)** | — | \$0 | Gradio demo + video + Resume v1; cross-family ablations (`Qwen3-4B`, `Llama-3.2-3B`), compare vs `SraVaani-1.0`, multi-seed error bars → workshop/conference paper. |

---

## 6. Immediate Next Steps on Ubuntu (Dec 17–20 Checklist)

Execute in this exact order before booting your MI300X droplet on **Dec 20**:

1. **Today (Dec 17) — Ubuntu Repo Setup + Gold Recording Batch #1:**
   - Initialize `~/marwari-voice-slm` on Ubuntu with the venv and folder structure above, create a GitHub repo, and request HF access to `google/gemma-3-27b-it`.
   - Record **30 starter Marwari clips** (`gold_001–010`, `031–036`, `051–058`, `076–078`, `091–093`) on a phone mic using `gold_eval_recording_sheet.md`, save under `marwari_gold_eval_kit/audio/`, and run `pack_gold_dataset.py` to test pushing `Ved-iitm/marwari-farmer-voice-eval-100` (private).
2. **Dec 18 — Write & Dry-Run Production P0 + P1 Scripts (Zero MI300X Spend):**
   - Extract `vaani_clean.py` (`clean_vaani_transcript`, `extract_audio`, `parse_speaker_id`, speaker-disjoint 90/10 train/val splitter) and unit-test locally with `pytest`.
   - Write `src/asr/train_whisper.py` (supports `--mode dryrun` on Colab T4 and `--mode full_bf16` on MI300X, `max_new_tokens=224`, logs WER/CER/SFR per epoch, saves held-out `(ref, hyp)` error pairs JSONL, pushes best checkpoint to `Ved-iitm/whisper-v3-turbo-marwari-vaani`).
   - Also run a quick Colab dry-run of `src/slm/sft_gemma.py` (5 steps on 20 dummy farmer examples) so both ASR and SLM pipelines are proven.
3. **Dec 19 — Finish Recording 100 Gold Clips + Prep `setup_mi300x.sh`:**
   - Record remaining **70 Marwari clips** (aim for 2–3 speakers total with family/friends) and update `Ved-iitm/marwari-farmer-voice-eval-100`.
   - Prepare `scripts/setup_mi300x.sh` + `scripts/run_p1_whisper.sh` ready for `git clone` on the droplet.
4. **Dec 20 — First MI300X Boot (Phase P0, ~2h max):**
   - Boot 1× MI300X droplet, verify ROCm PyTorch + `vLLM` + `trl` + `hf auth`, run 2-minute `train_whisper.py --mode dryrun` on ROCm, then **destroy the droplet** until ready to launch Phase P1 uninterrupted on Dec 21.

---

## 7. Instructions for Any AI Agent Picking Up This Project on Ubuntu

- Read this entire file before proposing architecture changes — all model choices (`Whisper-v3-turbo`, `Gemma-3-4B-IT`, `Gemma-3-27B-IT`, `Qwen2.5-72B-Instruct`), dataset leakage boundaries, and the 6 gotchas in Section 3 are **empirically verified**.
- Follow the **Zero Black Boxes** rule: explain math/tensor shapes clearly and verify understanding with 1–2 interview questions before wrapping logic in `TRL` or `vLLM`.
- Protect the **Jan 7 MI300X credit expiry** and **50.25-hour budget**: every script written for MI300X must support a fast `--dry-run` flag tested locally/on Colab first, and must push checkpoints + metrics to `Ved-iitm/*` on Hugging Face Hub automatically.
