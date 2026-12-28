# Round-2 Controlled Experiments Preregistration · 28 December 2026

> **Status:** Frozen prior to any Round-2 MI300X training, Dev-60 recording, or Round-2 Gold-100 inference. All Round-2 code, scripts, and this document are committed and pushed to `origin/main` before Session 1 launch; every MI300X script aborts on a dirty git tree and records the full 40-char commit SHA.
> **Hard Compute Cutoff:** 4 January 2027 EOD (AMD MI300X credit balance: about \$93.95 / \$100 remaining; Round-2 planned spend: **\$24 to \$28** across about 12 to 14 serial GPU-hours).
> **Working Thesis Title (post-Round-1 evidence):** *Does ASR-Error-Aware Training Improve Tool-Calling Language Models for Low-Resource Speech? A Controlled Study in Marwari* (RL / GRPO retired from the primary headline after Round-1's null actionable result: `33/90` vs `33/90`, `p=0.625`, blinded 72B Judge `44%` vs `44%`).

---

## 1. Frozen Round-1 Baseline Evidence & Stage-0 Pre-Registration Diagnostics

Round-1 P4a (`Ved-iitm/marwari-voice-p4-eval-results@d93e01fefc98c6eacefe504bbce9dcce8995d5b6`) and P4b (`@9bfe0680651e050e568596230027ae66250bcdd8`) remain permanently frozen as the original prespecified benchmark comparison. Stage-0 blind aggregate diagnostics (`outputs/round2_stage0/round1_did_reconciliation.json`, extracted strictly from score booleans with zero prompt or prediction text inspection) motivated Round 2 directly (this adaptive design dependence on Round-1 aggregate Gold metrics is disclosed explicitly in Section 2):

1. **Unproven ASR-specific causal mechanism on P1-ASR:**
   - `noisy_sft` vs `clean_sft` on Gold Clean: `+16.0 pp` (`52% -> 68%`, 95% CI `[+7.0, +26.0]`, McNemar `p=0.0015`).
   - `noisy_sft` vs `clean_sft` on Gold P1-ASR: `+12.0 pp` (`28% -> 40%`, 95% CI `[+5.0, +19.0]`, McNemar `p=0.0018`).
   - **Paired Difference-in-Differences (Clean-vs-P1-ASR interaction):** `DiD = -4.0 pp` (95% CI `[-15.0, +7.0]`, bootstrap `p=0.535`) on core task (`+4.12 pp`, CI `[-4.04, +12.37]` on Core Slot F1; `+2.0 pp`, CI `[-9.0, +12.0]` on Key Entity).
   - **Under heavier Zero-Shot Whisper noise (`31.92%` CER):** `DiD = +11.0 pp` (CI `[-1.0, +23.0]`, `p=0.088`) on core task, `+11.0 pp` (CI `[+1.0, +22.0]`, `p=0.049`) on all-slot task, **`+22.68 pp`** (CI `[+12.99, +32.78]`, `p<0.001`) on Core Slot F1, and **`+26.0 pp`** (CI `[+14.0, +38.0]`, `p<0.001`) on Key Entity.
   - **Conclusion:** Round-1 data cannot separate P2 ASR-style corruption from generic Devanagari text perturbation under P1-ASR. A 3-seed matched random-edit control (Arm C) is mandatory.

2. **Reconciled 2x2 Failure Decomposition (`noisy_sft_rl` on Gold-100, correcting the earlier 31-vs-29 label mismatch):**
   - `pass_both = 39`, `pass_clean_fail_p1 = 29`, `fail_clean_pass_p1 = 3`, `fail_both = 29` (`govt_scheme: 10, weather_forecast: 7, mandi_price: 6, crop_advisory: 5, clarify: 1`; sum = `29`).
   - `total_clean_fail = 32` (`govt_scheme: 12, weather_forecast: 7, mandi_price: 7, crop_advisory: 5, clarify: 1`; sum = `32`), dominated by `turn1_secondary_core_slot_mismatch = 12` and `turn1_key_entity_mismatch = 7` (`26/32` Turn 1, `6/32` Turn 2).
   - `total_p1_fail = 58`, overwhelmingly upstream in Turn 1 (`56/58 = 96.6%`: `turn1_key_entity_mismatch = 30`, `turn1_wrong_intent = 15`, `turn1_secondary_core_slot_mismatch = 9`, `turn1_schema_invalid = 2`; only `2/58` Turn-2 ungrounded replies, `0/58` style failures).
   - Actionable subset (`n=90`): `clean_sft = 22/90`, `noisy_sft = 33/90`, `noisy_sft_rl = 33/90`.

3. **Closed-Catalog Fuzzy Gazetteer Baseline (`E0`, Zero Gold Leakage, Intent-Conditioned):**
   - Built strictly from existing closed catalogs (`27` crops, `34` mandis/districts, `16` schemes, `15` issues in `src/evals/tools_mock.py` + `src/data/synth_farmer.py`) and tuned strictly on P2 `val.jsonl` `noisy_asr` (`n=500`): selected `min_sim=0.78`, `min_margin=0.02`, phonetic folding enabled (`clarify_fp = 0.0000`; `out_of_scope` false-positive rate `val = 0.1667`, `synth_test = 0.1333`).
   - Action key-entity exact accuracy: P2 `val_noisy` `67.27% -> 80.91%` (`+13.64 pp`), P2 `synth_test_noisy` `72.50% -> 84.55%` (`+12.05 pp`).
   - **Important evaluation scope disclosure:** `E0` is labeled `intent_conditioned_closed_catalog_entity_extraction` (it receives reference slot types to test closed-catalog entity recovery and does NOT predict intent or generate grounded Turn-2 replies; it is not directly comparable to end-to-end SLMs on full task success).

4. **CPU Tokenizer Budget Audit Across All 5,500 P2 v1 Rows (Reason for Uniform `256/256` Decoding Cap):**
   - `google/gemma-3-4b-it`: Turn-1 max `68` (`0 > 192`), Turn-2 max `84` (`0 > 128`).
   - `Qwen/Qwen3-4B` & `Qwen/Qwen2.5-72B-Instruct`: Turn-1 max `158` (`0 > 192`), **Turn-2 max `223`, p99 `190`, `1,578 / 4,840` (`32.6%`) exceed 128 tokens**, `0 > 256`.
   - **CPU Prompt Budget Check (`Qwen/Qwen2.5-72B-Instruct` 6-shot JSON prompt across all 500 `synth_test.jsonl` rows):** Turn-1 max `2,488` tokens, Turn-2 max `2,784` tokens, Turn-2 + `256` output max `3,040` tokens; `--max-model-len` defaults to `8,192` for comfortable headroom.
   - **Decision:** Raise `TURN1_MAX_NEW_TOKENS = 256` and `TURN2_MAX_NEW_TOKENS = 256` uniformly across ALL Round-2 evaluation arms (`src/slm/eval_sft.py`) and enforce ALL FOUR scorer/runner SHA-256 hashes (`rewards.py`, `tools_mock.py`, `run_eval_suite.py`, `eval_sft.py`) fail-closed in code while keeping the three frozen Round-1 scorer files bit-for-bit untouched.

5. **VAANI Speaker Verification (`ARTPARK-IISc/Vaani`):**
   - Stage-0 probe (`src/data/vaani_speaker_verify.py`) confirmed `status = "gated_pending"` (`403 GatedRepoError` on `audio/Marwari/train-00000-of-00038.parquet`; `38` Marwari + `36` Rajasthani shards present).
   - Policy: `speaker_disjoint_verified` remains strictly `false` unless gated access approves and `verify_speaker_join()` confirms 100% non-placeholder clip resolution, zero cross-partition basename collisions, and zero cross-partition `speakerID` overlap across `train`/`validation`/`test`.

---

## 2. Gold-100 Contamination Firewall, Selection Protocol & Explicit Disclosures

Gold-100 (`Ved-iitm/marwari-farmer-voice-eval-100@7759616a2a868d34e2c24e53e8cd262555dadc4b`) is an **observed benchmark** for Round 2 (Round-1 aggregate error decompositions and zero-shot noise DiD explicitly motivated Round-2 experiments). All Round-2 Gold-100 results will be reported explicitly as **secondary, prospective evaluations on a previously observed benchmark**, distinct from Round-1's untouched primary test.

1. **Zero Example Inspection:** Individual Gold-100 prompts, transcripts, prediction JSONLs, and `human_calibration_100.csv` remain sealed until ALL Round-2 datasets, prompts, thresholds, and model checkpoints are frozen and hashed.
2. **Gold-Free Development & Selection (`Dev-60` with `synth_val` fallback):**
   - **Dev-60** (`dev60_eval_kit/marwari_dev_60_prompts.jsonl`, SHA-256 `a507d4adc9341d94b15824e5ca5f838060eda142bf84b65f73f98e53963e3397`), stratified strictly from P2 `val.jsonl` (`mandi_price: 18, govt_scheme: 13, weather_forecast: 12, crop_advisory: 9, clarify: 4, out_of_scope: 4`; `gold_leakage_hits = 0`, `train_overlap_hits = 0`).
   - **Explicit Dev-60 caveats disclosed upfront:** (a) Dev-60 prompts are sampled from P2 `v1` `val.jsonl` (so `v1` phrasing may slightly favor `v1` arms on Dev-60; P2-v2 explicitly excludes Dev-60 via `--extra-exclude-jsonl` to guarantee zero leakage into v2 training); (b) `E0` FuzzyGazetteer hyperparameters `(0.78, 0.02)` were tuned on P2 `val.jsonl` (from which Dev-60 is drawn), so Dev-60 is in-sample for `E0` while Gold-100 is strictly out-of-sample; (c) Dev-60's planned speaker (Ved) is Gold-100's `spk_01` (15% of Gold-100), so speaker-level overlap with `spk_01` is disclosed explicitly.
   - **Implemented fallback (`--eval-split synth_val`):** If real Dev-60 audio recording slips, `run_r2_eval.py --eval-split synth_val --synth-val-jsonl ...` runs unbiased E2/E4 winner selection (`dev_selection_receipt.json`) cleanly on P2 `val.jsonl` / Arm D `val.jsonl` (zero Gold-100 access). Because E5 Whisper 5-best requires real speech audio, E5 is cut first per Section 5 stopping rules if real Dev-60 recording is skipped.
   - **Noise calibration:** All Arm D/F severity parameters come strictly from VAANI Marwari validation (`mean_cer=0.2051`, `median=0.1779`, `sub/del/ins=0.407/0.242/0.352`, SHA prefix `8650ad739e299461`), never calibrated toward Gold's `25.38%` CER.
   - **72B synthetic validation receipt:** Repaired `Qwen/Qwen2.5-72B-Instruct` must pass ALL 500 `synth_test.jsonl` rows (`>= 98%` overall clean & noisy `protocol_complete_rate` AND `>= 90%` on every one of the 6 locked intents), emitting `qwen72b_synth_validation_receipt.json` checked fail-closed before Gold-100.
   - **Dev selection & abstention freeze receipts:** Both `dev60` and `synth_val` automatically emit `dev_selection_receipt.json` (recording every candidate arm's `(name, group, seed, adapter, adapter_revision, dev_p1_task_core, dev_p1_slot_f1_core)` and binding `best_4b_arm_name` for E4 and `best_e2_group` for optional seeds 43/44, requiring the complete manifest arm set on Gold-100 to prevent partial-session selection bias). On `dev60` (canonical `(id, clean_text)` SHA-256 `29b3a70b028cb18a4c8559b820a45e3477570d4290cbacfd7725b59410f0821b`), `theta*` is selected from the single registered grid `(0.0, 0.25, 0.40, 0.55, 0.60, 0.75, 0.80, 0.99)` using single registered `uniform` weighting (defaulting to `--nbest-arm-name auto_dev_best`) and saved to `dev_abstention_receipt.json` (binding `theta`, `weighting="uniform"`, `nbest_arm_name`, `adapter`, `adapter_revision`, `dev_source_sha256`, and all 4 `scorer_hashes`). Gold-100 verifies every adapter's pinned `artifacts/sft_metrics.json` provenance before loading any weights, refuses to run N-best without a valid abstention receipt, refuses to run E4 merge without a complete selection receipt, and suppresses any Gold risk-coverage sweep (`risk_coverage_curve = None`).
3. **Immutable Frozen Scorer & Runner Fingerprints (Verified Fail-Closed in Code):**
   - `src/slm/rewards.py` SHA-256: `95ec543af2e3e61b8a87cc0bf7be0818dd0e6318e289037b9bc11cacd3df4278` (unchanged from Round 1)
   - `src/evals/tools_mock.py` SHA-256: `f64ceb998e1a85749a5834cde1499bc2a37985605fe8b210d317f4fd93a98dae` (unchanged from Round 1)
   - `src/evals/run_eval_suite.py` SHA-256: `77bb18e8bec06b01076696f0cdfd599b9474c3345d20dd2affc87a3a8c06a6eb` (unchanged from Round 1)
   - `src/slm/eval_sft.py` SHA-256: `f5c98aad98b5b3fce49d648954e53012739724673202b52f7f4bae08dc6f8e6a` (uniform `256/256` max_new_tokens for Gemma + Qwen)
4. **Single Complete Evaluation Release:** All 19 base preregistered arms (+ optional 2 extra seeds on a Dev-60 E2 winner) + E0 + E4 + E5 are validated against a strict manifest and evaluated in ONE single frozen Gold-100 pass, publishing every preregistered arm regardless of outcome.
5. **Human Calibration Separation:** Blinded grading of `human_calibration_100.csv` occurs ONLY AFTER all Round-2 training and freezes are complete.

---

## 3. Pinned 40-Character Artifact Revisions, Fixed Constants & Experiment Matrix

### 3.1 Pinned Immutable Hugging Face Revisions
| Artifact | Repo ID | Exact 40-Char Commit SHA |
|---|---|---|
| Teacher (P2-v2 synthesis) | `google/gemma-3-27b-it` | `005ad3404e59d6023443cb575daa05336842228a` |
| Gemma-3 4B base | `google/gemma-3-4b-it` | `093f9f388b31de276ce2de164bdc2081324b9767` |
| Qwen3 4B base | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| Qwen2.5 72B ref | `Qwen/Qwen2.5-72B-Instruct` | `495f39366efef23836d0cfae4fbe635880d2be31` |
| P1 Whisper ASR | `Ved-iitm/whisper-v3-turbo-marwari-vaani` | `7ce3f5dfa47295de1229d1fceef397a63d374a82` |
| Round-1 Clean-SFT s42 | `Ved-iitm/gemma-3-4b-marwari-clean-sft` | `b56d673925b9a40eb949ba2271caf2be5a9c7fd9` |
| Round-1 Noisy-SFT s42 | `Ved-iitm/gemma-3-4b-marwari-noisy-sft` | `f7b1db7a4db31cbfcd131b184f2e3bec3eb8b4b8` |
| P2 v1 paired dataset | `Ved-iitm/marwari-farmer-sft-5k` | `e01db5acc66405b684309ec7bbd44c844d580943` |
| Gold-100 eval dataset | `Ved-iitm/marwari-farmer-voice-eval-100` | `7759616a2a868d34e2c24e53e8cd262555dadc4b` |

### 3.2 Fixed Training & Decoding Constants (Verified Pre-Publish Before Every HF Push)
- **Dataset counts:** Exact `train=4,500`, `val=500`, `synth_test=500` (`0` drops). Base intent counts on `train`: `1350/990/900/720/270/270` (`mandi_price`/`govt_scheme`/`weather_forecast`/`crop_advisory`/`clarify`/`out_of_scope`). Note: on realistic arms D & F (`arm_view_only="noisy_asr"`), up to `<= 8%` (`<= 316` rows, hash-order-independent) of entity-destroyed action rows on `train` are honestly relabeled to `clarify` (leaving `val` targets 100% untouched).
- **Gemma-3-4B-IT:** BF16 LoRA (`r=32, alpha=64, dropout=0.05`, 7 language projections, `0` vision-tower params), `epochs=3`, `batch_size=8`, `grad_accum=2` (`eff_batch=16`, exact **`846`** optimizer steps), `lr=2e-4`, cosine warmup `5%`, `max_seq_len=1024`, `--checkpoint-select final`.
- **Qwen3-4B:** BF16 LoRA (`r=32, alpha=64, dropout=0.05`, 7 language projections, no `exclude_modules`), `enable_thinking=False`, exact inference-matched per-turn masking (`8,460` sequences -> exact **`1,587`** optimizer steps over 3 epochs at `batch_size=8, grad_accum=2`; matched within Qwen3 Clean vs Noisy; cross-family difference in optimizer steps & sequence weighting disclosed explicitly), `max_seq_len=1280`, `--checkpoint-select final`.
- **Decoding:** Deterministic greedy (`do_sample=False, num_beams=1`, `TURN1_MAX_NEW_TOKENS=256`, `TURN2_MAX_NEW_TOKENS=256`, `model.eval()`, `use_cache=True`).

### 3.3 Complete Registered Experiment Matrix & Falsifiable Decision Rules

| Exp ID | Arm / Component | Factor Varied | Fixed Controls | Seeds | New GPU Runs | Primary Metric & Falsifiable Decision Rule |
|---|---|---|---|---|---:|---|
| **E1 (Primary Causal Control)** | **Arm A (`gemma_v1_clean`)** vs **Arm B (`gemma_v1_learned`)** vs **Arm C (`gemma_v1_random`)** | Input corruption distribution: none vs P2 v1 ASR-style (`6.35%` SA-CER / `7.61%` NS-CER, `5.00` edits, `sub/del/ins=63.9/20.0/16.1`, `entity_edit_rate=25.71%`) vs uniform random Devanagari (`6.34%` SA-CER / `7.90%` NS-CER, `4.99` edits, `sub/del/ins=64.2/20.0/15.8`, `max_op_diff=0.003`, `entity_edit_rate=42.53%`) | Identical `train` IDs, `targets_sha256`, `846` steps, `Gemma-3-4B@093f9f388b31` | `42, 43, 44` (reuse full-parity-verified R1 `s42` A & B) | **7 SFT** (~80m) | **Primary Round-2 Hypothesis (H1, single deciding benchmark = Gold-100 P1-ASR 3-seed mean + 95% item bootstrap CI):** Arm B beats Arm C by **>= +3.0 pp** mean `task_success_core` on Gold-100 P1-ASR with **positive sign in all 3/3 seeds** (CI reported beside point rule; Dev-60 is diagnostic/selection only). Narrowed claim: tests P2 v1 ASR-style corruption vs uniform random Devanagari edits matched on edit count, CER, and op shares (entity-edit rate reported explicitly). |
| **E2 (2x2 Factorial)** | **Arm B (`v1, mild`)**, **Arm D (`v1, realistic`)**, **Arm E-clean (`v2, clean`)**, **Arm E-mild (`v2, mild`)**, **Arm F (`v2, realistic`)** | P2-v2 combined phrasing + extended optional-slot bundle (`v1` vs `v2` 5-register phrasing + Gate-8 v2 slot checks) x Realistic training bundle (mild `~6.4%` SA-CER vs VAANI-matched `~17.9%` NS-CER / `~16.5%` SA-CER + order-independent `<= 8%` multi-slot honest `clarify` relabeling) | `4,500` train dialogues, `846` steps, `Gemma-3-4B`, `seed=42` (+ optional `43, 44` on best Dev E2 arm only if it beats Arm B on Dev by `>= +3 pp`) | `42` (winner -> opt `43, 44`) | **1 P2-v2 vLLM** (~22m) + **4 SFT** (~45m) + opt **2 SFT** (~22m) | **H2a (Combined P2-v2 phrasing + extended-schema bundle, clean view):** `v2_clean` beats `v1_clean` on Gold Clean `task_success_core` by **>= +5.0 pp** (paired bootstrap + McNemar on clean view; explicitly attributed to the combined phrasing + extended optional-slot intervention). **H2b (Combined Realistic Noise + Honest Clarify Supervision, ASR view):** single deciding contrast is **`Arm D vs Arm B` (`v1, realistic` vs `v1, mild`)** by **>= +5.0 pp** on Gold P1-ASR with `<= 5.0 pp` clean regression (`Arm F vs E-mild` on `v2` reported as replication contrast; both SA-CER and NS-CER reported side by side; honestly attributed to combined noise-severity + clarify-supervision). |
| **E3 (Cross-Family Replication)** | `Qwen/Qwen3-4B` **Clean-SFT** vs **Noisy-ASR-SFT** (v1 paired dataset) | Model family & tokenizer (`Qwen3-4B@1cfa9a720891` 151k BPE vs `Gemma-3-4B` 262k SP) | Exact paired `train.jsonl`, identical `1,587` per-turn steps & targets within Qwen3 | `42, 43, 44` | **6 SFT** (~120m) | **H3 (Within-Qwen3 Generality):** Qwen3-4B Noisy-SFT beats Qwen3-4B Clean-SFT by **>= +5.0 pp** mean `task_success_core` on Gold-100 P1-ASR with **positive sign in all 3/3 seeds** (reporting tokenizer-invariant `val_content_bpb`). |
| **E4 (Repaired 72B Ref)** | `Qwen/Qwen2.5-72B-Instruct@495f39366efe` 6-shot full-schema ref | Fail-closed vLLM `StructuredOutputsParams(json=...)` 6-intent schema + canonical XML tag formatting + synced 15-issue `ADVISORY_TABLE`/weather-event prompt (`max_model_len=8192`) | Exact same `Qwen2.5-72B-Instruct@495f39366efe`, untouched frozen scorer | `42` | **1 vLLM synth** (~12m full 500) + **1 vLLM Gold** (~5m) | **H4 (Reference):** Must pass `>= 98%` overall & `>= 90%` per-intent `protocol_complete_rate` across ALL 500 `synth_test.jsonl` rows before Gold; on Gold P1-ASR, tests whether repaired 72B beats the **Dev-selected** best 4B arm (bound via `dev_selection_receipt.json`, zero Gold selection bias) by **>= +5.0 pp** (published alongside Round-1's strict `0.0%`). |
| **E5 (Whisper 5-Best & Abstention)** | P1 Whisper `num_beams=5` + frozen Dev-selected best 4B SLM with **single `uniform` weighting** | ASR 1-best vs 5-best oracle & Turn-1 agreement abstention (`theta*` frozen via `dev_abstention_receipt.json`) | Frozen P1 Whisper `@7ce3f5dfa472`, frozen best 4B SLM, single `uniform` weighting | `42` | **1 PyTorch pass** (~25m Dev-60 + Gold) | **H5a (Oracle ceiling):** 5-best raises oracle key-entity recall by **>= +8.0 pp** over beam-top-1 (preserving empty rank-0). **H5b (Turn-1 Action Safety):** Abstention (actual scored `clarify` outputs) reduces Turn-1 `wrong_action_rate_all` by **>= 30% relative** vs greedy 1-best (and reported vs beam-top-1) at **>= 80% `valid_response_coverage`**, reporting `action_coverage`, `actionable_correct_action_rate`, `actionable_false_clarify_rate`, and `non_action_false_action_rate`. |
| **E0 (Non-Neural Baseline)** | Frozen `FuzzyGazetteer(min_sim=0.78, min_margin=0.02)` | Closed-catalog phonetic fuzzy matching (`intent_conditioned_closed_catalog_entity_extraction`) | Zero neural parameters, tuned strictly on P2 `val` | deterministic | `$0` CPU | **H0 (Catalog baseline):** Standalone intent-conditioned key-entity exact accuracy vs exact-match baseline on Dev-60 (in-sample) and Gold P1-ASR (out-of-sample), plus `clarify_fp` and `oos_fp`. |

---

## 4. Statistical Analysis & Reporting Plan

1. **Multi-seed reporting (zero pseudo-replication):** Report per-seed scores (`s42`, `s43`, `s44`), seed mean and SD separately from item-level paired bootstrap 95% CIs (`n_boot=2000`, `seed=42`) and centered two-sided item-level bootstrap p-values over seed-averaged per-item differences `d_i = mean_s(B_{i,s} - A_{i,s})` (`n=100` items, never pooled as `n=300`).
2. **Primary Round-2 test (unadjusted):** Arm B (`gemma_v1_learned`) vs Arm C (`gemma_v1_random`) on Gold-100 P1-ASR `task_success_core` (3-seed mean + 95% item bootstrap CI + centered 3-seed bootstrap p-value + per-seed exact two-sided McNemar `p`-values + 3/3 seed sign consistency).
3. **Interaction (Diff-in-Diff) check:** Report seed-averaged Clean-vs-ASR `DiD` 95% CIs for Arm B vs A, Arm C vs A, and Arm B vs C.
4. **Complete Holm-Bonferroni secondary family:** Apply Holm-Bonferroni adjustment jointly across ALL registered secondary contrasts, using the **3-seed item-level bootstrap p-value** for multi-seed contrasts (eliminating seed-42 Round-1 reuse bias) and exact two-sided McNemar for single-seed contrasts: E1 non-primary pairs (`B vs A`, `C vs A`), E2 H2a on **Clean view** (`gemma_v2_clean` vs `gemma_v1_clean`), E2 ASR contrasts (`D vs B` deciding H2b, `E-mild vs E-clean`, `F vs E-mild` replication, `F vs D`), E3 Qwen3 (`qwen3_v1_learned` vs `qwen3_v1_clean`), E4 (`qwen72b_repaired` vs **Dev-selected** 4B via `dev_selection_receipt.json`), and E5 (Turn-1 wrong-action abstention vs greedy 1-best).
5. **Honest failure reporting:** Every registered arm in Section 3.3 is published regardless of outcome.

---

## 5. Compute Budget, Stopping Rules & Execution Order (Through Jan 4 EOD)

| Session | Droplet Image | Work | Est. GPU Time | Est. Cost | Hard Gate Before Proceeding |
|---|---|---|---:|---:|---|
| **Stage 0 (Local)** | Ubuntu CPU | Preregistration, DiD CI, Fuzzy Gazetteer, Arm C & Arm D verification, Dev-60 kit, hardened Round-2 stack + offline `pytest` (`134/134`) + **dual Codex & Claude audit + re-audit** + git push | `0 h` | `\$0.00` | `134/134` offline `pytest` + BOTH Codex & Claude clear all Blockers/Majors + clean pushed git SHA |
| **Session 1 (vLLM)** | `vLLM 0.29.0 (ROCm)` | `scripts/run_r2_session1_vllm.sh`: P2-v2 (`4,500/500/500`, `Gemma-3-27B@005ad3404e59`, excluding Gold-100 & Dev-60) + repaired 6-shot `Qwen2.5-72B@495f39366efe` on ALL `500` `synth_test.jsonl` rows (`>= 98%` overall, `>= 90%` per intent) | `~1.1 h` | `~$2.20` | P2-v2 `complete=True`, SHA verified; 72B `qwen72b_synth_validation_receipt.json` passed & SHA verified; destroy droplet |
| **Optional Dev-60 Rec** | Local Browser | Ved records 60 clips in `dev60_eval_kit/` (~12 min), packs to private `Ved-iitm/marwari-farmer-voice-dev-60` (fallback: `--eval-split synth_val`) | `0 h` | `\$0.00` | `60/60` 16 kHz mono WAV, `0` hard QC fails |
| **Session 2 (PyTorch)** | `ROCm PyTorch 2.15` | `scripts/run_r2_sft_matrix.sh` (`STAGE=e1_causal` then `e2_factorial`): E1 (`7` Gemma runs, `846` steps) + E2 (`4` factorial runs, `846` steps) + Dev selection + optional `2` E2 winner seeds | `~4.5 h` | `~$9.00` | Pre-publish parity verified BEFORE every HF push; all adapters SHA verified; destroy droplet |
| **Session 3 (PyTorch)** | `ROCm PyTorch 2.15` | `scripts/run_r2_sft_matrix.sh` (`STAGE=e3_qwen3`) + `scripts/run_r2_final_eval.sh` (`EVAL_SPLIT=dev60`): E3 (`6` Qwen3-4B runs, `1,587` steps) + Dev-60 eval & `dev_abstention_receipt.json` freeze | `~3.5 h` | `~$7.00` | Qwen3 paired parity & `val_content_bpb` verified; `dev_abstention_receipt.json` SHA verified; destroy droplet |
| **Session 4a + 4b (Final Freeze)** | `PyTorch` then `vLLM` | `scripts/run_r2_final_eval.sh` (`EVAL_SPLIT=gold100`, strict 19-arm manifest + Dev receipt + E0 + E5) then `scripts/run_r2_eval_72b_gold.sh` (E4 repaired 72B + combined Holm merge) | `~2.5 h` | `~$5.00` | Frozen scorer hashes & receipts pass; 100% remote SHA-256 verification off-instance on Ubuntu; destroy droplet |
| **Post-Freeze (Local)** | Ubuntu CPU | Blinded human grading of `human_calibration_100.csv` + `judge_72b --mode calibrate` for exact Human-vs-72B Cohen's $\kappa$ | `0 h` | `\$0.00` | Report exact $\kappa$ (overall + excl. zero-shot) |
| **Total** | | **Planned Round-2 Total (plus ~\$4 contingency buffer)** | **`~11.6 h`** | **`~$23 to $27`** | Leaves `~$67` unused buffer; stops strictly on or before Jan 4 EOD |

**Stopping / De-scoping Order if Engineering or Recording Time Slips:**
1. Cut E5 (5-best abstention) first ->
2. Cut E3 (Qwen3-4B) to 1 seed or defer to Jan-May college A100s ->
3. **NEVER cut** E1 (3-seed Clean vs Learned vs Matched Random), E2 (P2-v2 factorial), E4 (repaired 72B ref), or the single frozen Gold-100 evaluation firewall.
