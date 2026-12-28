# Marwari Voice Agent: Living Architecture, Evidence & Learning Map

> **Last updated:** 28 December 2026 (Phase P4a + P4b COMPLETE & locally SHA-256 verified `@d93e01fefc98` / `@9bfe0680651e`: deterministic primary `+12.0` pts `p=0.0018`, blinded 72B Judge `+9.0` pts `44%` vs `35%`, tuned-arm cross-verifier $\kappa=0.755$; ~\$6 / \$100 spent -> ~\$94 left for highest-ROI post-P4 upgrades!)
> **Hard compute deadline:** **4 January 2027 EOD** (travel Jan 5/6; \$100 AMD MI300X credits expire Jan 7)
> **MI300X budget spent:** about **\$6.00 / \$100** (about \$94.00 / ~47 GPU-hours remaining before Jan 4)
> **Source of truth:** [STATUS.md](../STATUS.md) (live verified state), [PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md) (research design), [docs/decisions.md](decisions.md) (locked choices)

---

## 1. The Core Idea in 30 Seconds

**Working title:** *Hear the Dialect, Fix the Error: ASR-Error-Robust Small Language Models via Verifiable-Reward Post-Training for Low-Resource Indic Voice Agents*

Low-resource Indic voice agents break in a chain:
1. Off-the-shelf ASR mangles Marwari words, crops, mandis, and numbers (we measured **58.38% WER** zero-shot on 25 VAANI Marwari clips and **65.51% WER** on the full official VAANI Marwari validation set).
2. Even after fine-tuning Whisper on all available VAANI Rajasthani + Marwari speech, real Marwari test WER is still **38.14%**.
3. Untuned 4B SLMs either fail to emit valid tool-call JSON on noisy transcripts or hallucinate prices, subsidies, and weather numbers.

**Our hypothesis:** Instead of assuming clean ASR, we:
1. Fine-tune `openai/whisper-large-v3-turbo` (809M) on real VAANI speech (**Phase P1**, DONE).
2. Extract real Whisper error distributions strictly from the **validation** split (never test), and distill a paired `(clean_text, noisy_asr)` two-step tool-calling dataset using `google/gemma-3-27b-it` + deterministic Python tools + 8 verification gates (**Phase P2**, DONE).
3. Train `google/gemma-3-4b-it` (4.3B) under matched ablations: **Zero-Shot** vs **Clean-SFT** vs **Noisy-ASR-SFT** (**Phase P3a**, NEXT) vs **Noisy-ASR-SFT + Verifiable-Reward RL (GRPO / DPO)** (**Phase P3b**).
4. Evaluate all arms on an untouched **100-clip human-recorded Marwari Gold Set** using deterministic metrics plus an independent cross-family judge (`Qwen/Qwen2.5-72B-Instruct`, calibrated against human grades via Cohen's $\kappa$) (**Phase P4**).

---

## 2. Where We Came From -> Where We Are -> Where We Are Going

```mermaid
flowchart LR
    M["Foundations (Modules 1-4)\nColab CPU/T4\nDONE"] --> P0["P0: ROCm + HF Probe\nMI300X PyTorch (3m)\nDONE"]
    P0 --> P1["P1: Whisper-v3-turbo\nMI300X PyTorch (21m)\nDONE"]
    P1 --> P2["P2: 5.5k Paired Synth\nMI300X vLLM 27B (21m)\nDONE"]
    P2 --> P3A["P3a: Clean vs Noisy SFT\nMI300X PyTorch (~35m)\nNEXT (Dec 26)"]
    P3A --> MVP["Live Voice Agent MVP\nLocal + Gradio\nDec 26-27"]
    MVP --> P3B["P3b: GRPO / Verifier DPO\nMI300X PyTorch\nDec 28"]
    P3B --> P4["P4: 3-Layer Eval + 72B Judge\nMI300X on Gold-100\nJan 2-4"]
    G1["Gold Batch #1 (30 clips)\nspk_01 + spk_02\nDONE"] -.-> P4
    G2["Gold Batch #2 (70 clips)\nspk_02 + spk_03\nDec 30 - Jan 1"] -.-> P4
```

| Stage | Status | Hardware / Runtime | Private HF Artifact | Key Verified Result |
|---|---|---|---|---|
| **Modules 1 to 4** | DONE (Dec 17) | Free Colab CPU/T4 | Scratch checks | Gemma-3-4B uses `16` vs Qwen3 `46` tokens on Marwari; `-100` mask grad = `0.00000000`; zero-shot Whisper WER `58.38%` (25 clips) |
| **Phase P0** | DONE (Dec 24) | MI300X PyTorch (`2m 48s`) | `Ved-iitm/p0-smoke-whisper` (scratch) | Verified ROCm BF16 Whisper + 5-step Gemma-3-4B LoRA (`29.8M` trainable, `0` vision params, `14.11 GB` peak VRAM, `val_ce 4.56 -> 1.93`) |
| **Phase P1 (ASR)** | DONE (Dec 24) | MI300X PyTorch (`20m 55s`, ~\$0.70) | `Ved-iitm/whisper-v3-turbo-marwari-vaani` | Official Test WER **`36.06%`** (CER `18.36%`, SFR `100.00%`); **Marwari `38.14%`** (down from `65.51%` zero-shot val); `referenceImage` gap `+0.11` pts |
| **Gold Batch #1** | DONE (Dec 25) | Local recorder UI (`30/30` clips) | `Ved-iitm/marwari-farmer-voice-eval-100` | `30/30` 16 kHz mono WAVs (`spk_01`: 15, `spk_02`: 15, `0` QC warnings), sealed for P4 |
| **Phase P2 (Data)** | DONE (Dec 25) | MI300X vLLM (`21m 14s`, ~\$0.85) | `Ved-iitm/marwari-farmer-sft-5k` | Exact `4,500 / 500 / 500` paired rows (`65.37%` acceptance, `0` foreign script, `0` Gold leakage, `mean_noisy_vs_clean_cer=6.36%`) |
| **Phase P3a (SFT)** | **DONE (Dec 26)** | MI300X PyTorch (`25m 15s`, ~\$1.20) | `Ved-iitm/gemma-3-4b-marwari-{clean,noisy}-sft` | Paired parity (`846` steps); Noisy-SFT cut `val_noisy` CE `-30.2%` (`0.2014 -> 0.1405`) and shrank Clean->Noisy gap `90.7%` (`+0.0713 -> +0.0066`) |
| **Live Voice MVP** | **DONE & Live-Smoked (Dec 26)** | MI300X live smoke + Local Gradio 6.33 | `src/demo/` | `6/6` locked intents + 1 real VAANI audio clip passed on live `Whisper P1` + `Gemma-3-4B Noisy-SFT` (`schema=True`, `grounding=pass`, `2.4 to 3.9s` eager) |
| **Phase P3b (RL)** | **DONE (Dec 27)** | MI300X PyTorch (`33m 45s`, ~\$1.25) | `Ved-iitm/gemma-3-4b-marwari-noisy-grpo@be5fdd7b9877` | Free-running val: Noisy-SFT beat Clean-SFT `+9.2` pts (`85.8% -> 95.0%`, novel `+10.9` pts, `96.7%` counterfactual); pilot (`10.94%` mixed < `20%`) triggered Verifier-DPO (`22` pairs, `12` steps, `KL=0.062`) -> doubled unseen greetings `40% -> 80%`, `val_clean` `99.2%`, novel `val_noisy` `94.6%` (`94.4%` overall) |
| **Gold Batch #2** | **DONE (`100/100` clips, Dec 27)** | Human speakers (`spk_01:15`, `spk_02:50`, `spk_03:35`) | `Ved-iitm/marwari-farmer-voice-eval-100@7759616a2a86` | Complete 100-clip multi-speaker Gold benchmark (`514.2s`, 16 kHz mono WAV; quiet `spk_03` mic gain covered via raw + peak-limited `-18 dBFS` RMS ablation) |
| **Phase P4a (3-Layer Eval)** | **DONE (Dec 28)** | MI300X PyTorch (`27m`, ~\$1.00) | `Ved-iitm/marwari-voice-p4-eval-results@d93e01fefc98` | **25/25 locally SHA-256 verified:** P1 Whisper cut Gold-100 WER `71.2% -> 62.5%` (`-8.8` pts), DEER `71.4% -> 56.7%` (`-14.7` pts); Primary `noisy_sft` vs `clean_sft` **`+12.0` pts** (`28% -> 40%`, `p=0.0018`); **`noisy_sft_rl` best at `42.0%` (`+14.0` pts, `p=0.0005`, Slot F1 `0.626`, Raw Grounding `96%`)**; Merged BF16 `1.75x` faster (`2.13s` E2E, `34.95 tok/s`, `8.81 GB`) |
| **Phase P4b (72B Judge)** | **DONE (Dec 28)** | MI300X vLLM 0.29.0 (`3.97m`, ~\$0.55) | `Ved-iitm/marwari-voice-p4-eval-results@9bfe0680651e` | **7/7 locally SHA-256 verified:** `400/400` (`100%`) parsed; blinded 72B Judge `noisy_sft=44%` & `noisy_sft_rl=44%` vs `clean_sft=35%` (**`+9.0` pts**, CI `[+1, +17]`); tuned-arm cross-verifier **$\kappa=0.7549$** (`88.3%` agreement); `human_calibration_100.csv` ready (`25/arm`). Note: 6-shot `Qwen2.5-72B` ref got `0%` strict (omitted `</tool_call>`; relaxed Turn-1 core slots `59%` clean / `42%` P1-ASR) |

---

## 3. System Architecture (Two Separate Flows)

### Flow A: Offline Training & Verification Factory (Zero Leakage)

```mermaid
flowchart TD
    V["VAANI Official Splits\nTrain 7,243 | Val 1,945 | Test 1,914"] --> W["Phase P1: Whisper-v3-turbo Full BF16"]
    W --> VE["Validation ASR Errors ONLY\n764 Marwari pairs (allow_p2_noise=True)"]
    W --> TE["Official Test Errors\nHARD-BLOCKED from P2"]
    VE --> G27["Phase P2: Gemma-3-27B Teacher (vLLM)\nGenerates clean_text, noisy_asr, reply"]
    TM["Deterministic Python Tools\nsrc/evals/tools_mock.py"] --> G27
    G27 --> GATES["8 Deterministic Gates\nSchema + Foreign Script + Grounding + Slot Alignment + Gold-100 Guard"]
    GATES --> DS["Private HF Dataset (5,500 rows)\n4,500 train | 500 val | 500 synth_test"]
    DS --> C["P3a Arm 1: Clean-SFT\nGemma-3-4B BF16 LoRA"]
    DS --> N["P3a Arm 2: Noisy-ASR-SFT\nGemma-3-4B BF16 LoRA"]
    N --> RL["P3b: Noisy-SFT + GRPO / Verifier DPO\n4 Python Verifiable Rewards"]
    C --> P4["Phase P4: 3-Layer Eval on Sealed Gold-100\nDeterministic Metrics + Qwen2.5-72B Judge"]
    N --> P4
    RL --> P4
```

### Flow B: Live Two-Step Farmer Voice Agent (Locked 6-Intent Contract)

Every user query maps to one of **6 locked intents** (`mandi_price`, `weather_forecast`, `govt_scheme`, `crop_advisory`, `clarify`, `out_of_scope`) using flat JSON slots and strict XML boundaries (`<tool_call>`, `<tool_result>`, `<reply>`):

```mermaid
flowchart LR
    A["16 kHz Marwari Audio"] --> B["Whisper-v3-turbo\n(Phase P1)"]
    B --> C["Noisy Devanagari Text"]
    C --> D["Gemma-3-4B SLM\nTurn 1"]
    D --> E["tool_call JSON"]
    E --> F["Deterministic Agri Tool\ntools_mock.py"]
    F --> G["tool_result JSON\n(masked -100 in SFT)"]
    G --> H["Gemma-3-4B SLM\nTurn 2"]
    H --> I["reply (<40 words,\nno markdown, grounded)"]
    I --> J["Off-the-shelf TTS"]
```

- **Action intents** (`mandi_price`, `weather_forecast`, `govt_scheme`, `crop_advisory`): 2 assistant turns. Turn 1 outputs `<tool_call>{flat JSON}</tool_call>`, Python runs `execute_tool_call()` and injects `<tool_result>{JSON}</tool_result>` as a user message, and Turn 2 outputs `<reply>...</reply>` grounded strictly in `<tool_result>`. During SFT, `<tool_result>` tokens are masked to `-100` so the SLM never learns to imitate or fabricate database JSON.
- **Non-action intents** (`clarify`, `out_of_scope`): 1 assistant turn emitting `<tool_call>...</tool_call>\n<reply>...</reply>` directly with no tool call needed.

**Concrete example from our real Phase P2 `google/gemma-3-27b-it` outputs:**
- **Clean query:** `डीडवाना मंडी में आज तारामीरा और चणा का rate क्या है, बता दो।`
- **Noisy ASR query:** `दीदवाना मंडी में आज तारामीरा और चना का रेट क्या है, बता दो।`
- **Turn 1 (supervised):** `<tool_call>{"intent":"mandi_price","crop":"taramira,chana","mandi":"didwana","day":"today"}</tool_call>`
- **Tool result (masked `-100`):** `<tool_result>{"status":"ok","quotes":[{"mandi":"didwana","crop":"taramira","min_price":4880,"max_price":5380,...},{"mandi":"didwana","crop":"chana","min_price":5830,"max_price":6400,"trend":"up",...}]}</tool_result>`
- **Turn 2 (supervised):** `<reply>डीडवाना मंडी में तारामीरा का रेट 4880 से 5380 तक है, और चणा 5830 से 6400 तक। चणा का भाव ऊपर जा रिया है।</reply>`

---

## 4. Verified Metrics & Honest Limitations

### What Is Proven (Live Measured)
1. **Tokenizer advantage (`Gemma-3-4B` vs `Qwen3-4B`):** On Marwari text, Gemma-3-4B uses `1.58 tokens/word` (`2.38 chars/token`, `16` tokens on a sample mandi query) vs Qwen3-4B `4.34 tokens/word` (`0.87 chars/token`, `46` tokens due to UTF-8 byte splits).
2. **Phase P1 Whisper ASR (`Ved-iitm/whisper-v3-turbo-marwari-vaani`):**
   - Validation WER dropped from `70.17%` (Epoch 0 zero-shot) to `37.05%` (Epoch 3 best); Marwari val WER dropped `65.51% -> 39.40%` (`-26.11` pts abs).
   - Untouched official test (1,914 clips): All WER **`36.06%`** (CER `18.36%`, SFR `100.00%`); **Marwari `38.14%`** (`Nagaur` `37.12%`, `Churu` `38.57%`); Rajasthani `34.76%`.
   - Seen vs unseen `referenceImage` test gap: `+0.11` pts (`36.04%` vs `36.15%`), ruling out image-caption memorization.
3. **Phase P2 Paired Synthetic Dataset (`Ved-iitm/marwari-farmer-sft-5k`):**
   - Exact `4,500` train / `500` val / `500` synth_test across all 6 intents (`65.37%` acceptance across `8,414` evaluated candidates in `21.24 min`).
   - Noise split: `4,420` teacher-conditioned on P1 Marwari validation exemplars + `1,080` hybrid P1 confusion fallback.
   - Passed `0` foreign-script hits across all `16,500` strings (after patching Bengali `कुসুম` leakage caught in the 24-row smoke run), `0` Gold-100 leakage, and local `resolve_sft_records(mode="lora_bf16")` ingestion.
4. **Engineering reliability:** `123/123` local offline pytest checks pass; Phase P2, P3a, `src/demo/`, Phase P3b, and Phase P4 all passed independent read-only Codex + Claude reviews before MI300X runs.
5. **Phase P4a Untouched Gold-100 Proof (`Ved-iitm/marwari-voice-p4-eval-results@d93e01fefc98`):**
   - Full stack progression on real human speech (`n=100`, 3 speakers): `0.0%` (ZS Whisper + ZS Gemma) -> `8.0%` (ZS Whisper + Clean-SFT) -> `28.0%` (P1 Whisper + Clean-SFT) -> `40.0%` (P1 Whisper + Noisy-SFT, primary `p=0.0018`) -> **`42.0%`** (P1 Whisper + Noisy-SFT + Verifier-DPO, `p=0.0005`, `0.626` Core Slot F1, `96.0%` Raw Factual Grounding).
   - Even under raw zero-shot Whisper (`71.2%` WER), Noisy-SFT beat Clean-SFT by `+27.0` pts (`8.0% -> 35.0%`, `p=1.1e-7`), outperforming P1 Whisper + Clean-SFT (`28.0%`).
   - Merging LoRA cut paired E2E latency (excl. TTS) from `3.53s` to **`2.13s`** (`1.75x`, `34.95 tok/s`, `8.81 GB` VRAM) with `0.43` vs `0.42` merged-vs-unmerged task parity.

### Honest Limitations & Open Risks (Do Not Hide These)
1. **VAANI speaker disjointness is NOT formally verified (`speaker_disjoint_verified=false`):** `ARTPARK-IISc/Vaani-transcription-part` omits explicit `speakerID` on most clips (5,452 train, 1,414 val, 1,532 test unresolved), though `audio_basename_overlap=0`, `audio_hash_overlap=0`, and `parsed_speaker_overlap=0`. Full verification requires matching against gated `ARTPARK-IISc/Vaani`.
2. **Real-world sim-to-real gap is large (`94.4%` synthetic noisy vs `42.0%` real Gold-100):** Real Gold-100 Whisper WER is `62.47%` (`25.38%` CER, `56.71%` DEER) vs P2's `6.36%` synthetic CER, and even clean human Gold-100 prompts cap at `68.0%` (lowest on `govt_scheme=52.0%`). This directly identifies the highest-ROI target for remaining MI300X credits after Phase P4b.
3. **RL binary Core Task delta on Gold-100 is underpowered at `n=100`:** `noisy_sft_rl` improved Core Slot F1 significantly (`+4.07` pts, CI `[+0.83, +7.95]`) and held `+2.0` pts on Core Task (`40% -> 42%`, `3/1`, `p=0.625`), plus doubled unseen greetings (`40% -> 80%`). Cross-family `Qwen2.5-72B` judging + human calibration (`Phase P4b`) remain to be run next.

---

## 5. Codebase Map (Where Everything Lives)

| Area | File | Role |
|---|---|---|
| **State & Governance** | [STATUS.md](../STATUS.md), [PROJECT_CONTEXT.md](../PROJECT_CONTEXT.md), [docs/decisions.md](decisions.md), [AGENTS.md](../AGENTS.md) | Live evidence log, thesis spec, locked architectural choices, assistant rules |
| **Cross-Chat Sync** | [scripts/sync_state.py](../scripts/sync_state.py) | Atomic gitignored event log (`.agent_sync/events/`) and archived Codex/Claude reviews (`.agent_sync/reviews/`) |
| **Phase P1 (ASR)** | [src/data/vaani_clean.py](../src/data/vaani_clean.py), [src/asr/train_whisper.py](../src/asr/train_whisper.py), [src/asr/eval_asr.py](../src/asr/eval_asr.py), [scripts/run_p1_whisper.sh](../scripts/run_p1_whisper.sh) | VAANI cleaning, overlap audit, full BF16 Whisper training, WER/CER/SFR eval, HF upload |
| **Gold Recording** | [src/data/gold_recorder.py](../src/data/gold_recorder.py), [src/data/gold_recorder_app.py](../src/data/gold_recorder_app.py), [scripts/record_gold_clips.sh](../scripts/record_gold_clips.sh) | Stratified 100-prompt phone recording studio, QC validation, private HF parquet upload |
| **Phase P2 (Tools & Synth)** | [src/evals/tools_mock.py](../src/evals/tools_mock.py), [src/data/synth_farmer.py](../src/data/synth_farmer.py), [scripts/run_p2_synth.sh](../scripts/run_p2_synth.sh) | Deterministic Rajasthan agri tools, strict schema & adversarial grounding checks, 8-gate vLLM paired dataset generator |
| **Phase P3a (SFT)** | [src/slm/sft_gemma.py](../src/slm/sft_gemma.py), [scripts/run_p3a_sft.sh](../scripts/run_p3a_sft.sh) | Two-step `-100` masked BF16 LoRA trainer, `val_content_bpb`, paired Clean-SFT vs Noisy-SFT runner with parity check |
| **Live Voice MVP** | [src/demo/agent_pipeline.py](../src/demo/agent_pipeline.py), [src/demo/app.py](../src/demo/app.py) | End-to-end Whisper -> Gemma-3-4B -> `tools_mock.py` -> edge-tts pipeline + Gradio 6.x UI (`--mock` & live HF modes) |
| **Tests** | `tests/test_*.py` (`108` tests) | Offline CPU verification of VAANI splits, Whisper, recorder, tools, P2 gates, SFT masking, demo pipeline, sync state |
| **Not Built Yet** | `src/slm/rewards.py`, `src/slm/grpo_gemma.py`, `src/evals/run_eval_suite.py` | Phase P3b GRPO/DPO, Phase P4 3-layer eval + 72B judge |

---

## 6. First-Principles Learning & Viva Curriculum (4 Modules)

Reading Sections 1 to 5 gives you the big picture. To own every line in an MTech viva or ML engineer interview, run these **4 short `torch-viva` sessions (15 to 20 min each)** in a **separate Learning & Viva conversation** in this workspace:

| Module | Topic | Code to Inspect | Core Concepts & Oral Checkpoints |
|---|---|---|---|
| **Module A** | Phase P1 Whisper ASR | `src/asr/train_whisper.py`, `src/data/vaani_clean.py` | Log-Mel spectrogram -> encoder-decoder cross-entropy; forced `<\|hi\|>` prefix; BF16 vs FP16 GradScaler; WER/CER/SFR math; why `referenceImage` `+0.11` pts disproves memorization |
| **Module B** | Phase P2 Data & Grounding | `src/data/synth_farmer.py`, `src/evals/tools_mock.py` | Why `validation` errors feed P2 while `test` is hard-blocked; consonant/matra-preserving confusion sampling; how `verify_reply_grounded` catches numeric/unit hallucinations; why synthetic CER `6.36%` < real `20.51%` |
| **Module C** | Phase P3a Two-Step SFT & LoRA | `src/slm/sft_gemma.py`, `scripts/run_p3a_sft.sh` | Exact `-100` multi-turn masking across `<tool_call>` -> `<tool_result>` -> `<reply>`; `val_content_bpb` vs raw PPL; LoRA `W + (alpha/r) B A` shapes, VRAM math, `exclude_modules=".*vision_tower.*"`, and matched-step Clean vs Noisy parity |
| **Module D** | Phase P3b RL & Phase P4 Eval | `PROJECT_CONTEXT.md` (before coding P3b/P4) | Why verifiable rewards (`schema`, `slots`, `grounded`, `voice_style`) fix exposure bias SFT misses; GRPO group-normalized advantage & KL penalty vs verifier-scored DPO; cross-family `Qwen2.5-72B` judge & Cohen's $\kappa$ |
