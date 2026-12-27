# Project decisions

## 21 December 2026

- Use Marwari-Voice-Agent as the working repository. The separate research checkout retains the historical conversations. Keep one current progress log in this checkout.
- The existing six-intent protocol in [sft_gemma.py](../src/slm/sft_gemma.py) governs evaluation. The paired scorer accepts native flat JSON. The legacy speech example is optional. This preserves training targets and existing recordings.
- Keep the 100 gold prompts for independent evaluation. Record actual speakers honestly, even if one person covers several batches. Speaker aliases identify people, while batches group prompts.
- Treat the [earlier evaluation-first brief](research-brief.md) as a proposal for a focused comparison. The broader six-intent project remains active. Training and publication decisions require current evidence.
- Use the [VAANI audit](vaani-audit.md) to evaluate split assumptions. A unique placeholder for each missing ID cannot prove speaker separation.

## 24 December 2026

- Lock the primary MI300X execution plan through **4 January 2027 EOD** (before user travel on 5/6 January and credit expiry on 7 January) to the six-intent pipeline: Whisper P1 -> 27B/72B synthetic paired data P2 -> Gemma-3-4B Clean/Noisy SFT + GRPO (with verifier-scored DPO fallback if online GRPO stalls on ROCm) P3 -> Qwen2.5-72B cross-family judge eval P4. Keep the two-recognizer deferral brief parked as a fallback angle.
- Default Phase P1 Whisper training on `ARTPARK-IISc/Vaani-transcription-part` to `--split-policy official` (`train` / `validation` / one-shot `test` on best validation checkpoint), selecting checkpoints on `Marwari` validation WER while keeping `Marwari`, `Rajasthani`, per-district, and seen-vs-unseen `referenceImage` metrics explicitly visible. Do not claim verified speaker-disjoint splits while unresolved fallback IDs remain (`speaker_disjoint_verified` must be `True` only when zero unresolved IDs and zero parsed-ID overlaps exist).
- Keep `official_test_asr_errors.jsonl` strictly out of Phase P2 synthetic noise injection; use only `heldout_val_asr_errors.jsonl` from `validation` for P2 error patterns.
- Adopt the Hybrid (Mode 3) independent review gate: one active editor per file; after a milestone passes local offline `pytest`, prepare an adversarial review packet (exact diff/files, invariants to attack, counterexample-backed findings) and, upon explicit user approval, run read-only Codex (`codex exec --sandbox read-only`) for code/diff/test audits and Claude via local `agent-bridge` for major red-team gates (data leakage, reward hacking, evaluation validity, and pre-MI300X launch checks). Treat every reviewer finding as a hypothesis to verify against code/tests before changing behavior.
- Following the first Hybrid pre-MI300X audit (Codex + Claude on `d158571`), separate `parsed_candidate_ids_disjoint` from `speaker_disjoint_verified` (kept `False` without verified full-VAANI `speakerID` provenance), make Phase P0 an executable ROCm + private HF write probe (`scripts/run_p0_smoke.sh`) running non-streaming `full_bf16` Whisper (`--eval-test`) plus true 5-step BF16 Gemma-3-4B language-model-only LoRA, and require Phase P1 (`scripts/run_p1_whisper.sh`) to push per improved epoch with an EXIT-trap log upload and remote Hub manifest verification. Park one architectural action for Phase P2: settle a two-step `tool_call -> tool_result -> reply` turn boundary before generating synthetic farmer SFT data so replies are grounded in tool outputs rather than emitted before tool execution.

## 25 December 2026

- Finalized the two-step `<tool_call> -> <tool_result> -> <reply>` turn contract while preserving the six locked intents and flat JSON slots:
  - Action intents (`mandi_price`, `weather_forecast`, `govt_scheme`, `crop_advisory`) emit Turn 1 `<tool_call>{flat JSON}</tool_call>`, receive deterministic `<tool_result>{JSON}</tool_result>` from `src/evals/tools_mock.py` (masked to `-100` in SFT), and emit Turn 2 `<reply>...</reply>` grounded strictly in `<tool_result>` (using standard digits so `verify_reply_grounded()` deterministically catches hallucinated numbers).
  - Non-action intents (`clarify`, `out_of_scope`) complete in one assistant turn (`<tool_call>{flat JSON}</tool_call>\n<reply>...</reply>`).
- Stratified Batch #1 gold recordings into `batch1_a` (15 clips, `spk_01`) and `batch1_b` (15 clips, `spk_02`) across all 5 Batch #1 intents to enable 2-speaker evaluation without confounding speaker identity with intent.
- Standardized cross-chat operational awareness via atomic gitignored event files (`scripts/sync_state.py` -> `.agent_sync/events/` and `.agent_sync/reviews/`) referenced from `AGENTS.md`, while keeping `STATUS.md` and tracked source files single-writer in the main chat.
- Upgraded headless Claude red-team reviews to `claude -p --permission-mode plan --tools "Read,Glob,Grep" --no-session-persistence --strict-mcp-config` (matching `codex exec --sandbox read-only`) so both independent reviewers can run non-interactively after explicit user authorization without manual prompt pasting.

## 27 December 2026

- **Frozen Phase P4 Gold-100 Evaluation Protocol (locked strictly before any model evaluates Gold-100):**
  - **Prespecified Primary Hypothesis:** `noisy_sft` vs `clean_sft` on `gold_p1_asr` `task_success_core` (paired 2,000-resample bootstrap 95% CI + exact two-sided McNemar test). All other arm/metric comparisons receive Holm-Bonferroni familywise adjustment; item-level CIs are explicitly reported as conditional on the recorded Gold speakers.
  - **Frozen Core vs All-Slot Equivalence Rules (`src/slm/rewards.py`):**
    1. `CORE_SLOTS_BY_INTENT["mandi_price"]` includes `period` (and suppresses default `day="today"` when `period` is present) so historical-comparison prompts like `gold_023` (`period="last_week"`) cannot falsely pass on a plain `day="today"` call.
    2. `CORE_SLOTS_BY_INTENT["weather_forecast"]` evaluates `(district, day, days)` cleanly while keeping optional `event` inside `all_slots_normalized`, because all 900 P2 training weather rows carry `event` whereas 7/20 Gold weather prompts omit it.
    3. For `govt_scheme` (`pmfby`), `(season="rabi"|"kharif"|"commercial", query="premium")` canonicalizes to `query="premium_rabi"|"premium_kharif"|"premium_commercial"` to match P2 training targets.
    4. Explicit comparison/threshold slots in `gold_tool_call` (`threshold`, `threshold_c`, `threshold_kg`, `amount`, `amount_lakh`, `land_ha`, `hp`, `crop_age_days`) are passed to `verify_reply_grounded(..., extra_allowed_nums=...)` so factual threshold comparisons (e.g. `gold_018`, `gold_040`, `gold_047`) are not falsely flagged as hallucinations while tool-result semantics remain enforced.
    5. Turn-2 action replies strictly reject extraneous text or tags outside the single `<reply>...</reply>` boundary (`require_only_reply=True`).
  - **Cross-Family Judge & Calibration Integrity (`src/evals/judge_72b.py`):**
    - `Qwen/Qwen2.5-72B-Instruct` evaluates ONLY the 4 whitelisted Gemma-3-4B arms (`zero_shot_base`, `clean_sft`, `noisy_sft`, `noisy_sft_rl`) using opaque cryptographic random case IDs (`private_key_map/` separated from human CSV). The 72B 6-shot full-schema run is labeled **`qwen72b_fewshot_ref`** (not an "upper bound").
    - Judge `grounding_ok` is calibrated against raw factual grounding (`raw_factual_grounded`), separately from entity-gated `grounded_task_rate`.
    - Cohen's $\kappa$ returns `None` when expected disagreement is zero (never fabricated `1.0`), uses Gold-ID cluster bootstrap when multiple arms share Gold IDs, and reports both overall and excluding `zero_shot_base`. Human calibration exports 1 arm per distinct Gold ID (`100` distinct Gold IDs, `25` per arm).
  - **Fail-Closed Gold-100 Publication:** Production `runs/<RUN_ID>/` strictly requires all 100 canonical Gold IDs (`gold_001`..`gold_100`) decoded via SoundFile (`Audio(decode=False)`) and verified `private=True` HF dataset repo; partial previews are isolated under `previews/<RUN_ID>/`.
  - **Exploratory Peak-Limited `-18 dBFS` RMS Audio Ablation (`spk_03` quiet mic gain):** Because all 35 `spk_03` recordings have clean SNR (`31.5` to `45.4 dB`) but quiet raw mic gain (`-51.4` to `-44.3 dBFS`, shifting Whisper log-mel mean by `-0.85`), Phase P4a reports raw audio as the primary prespecified benchmark and adds a peak-limited (`0.95`) `-18 dBFS` RMS-normalized exploratory ablation (`gold_p1_asr_rms18`, logging achieved RMS and peak-limit flags per clip, Holm-adjusted as exploratory).



