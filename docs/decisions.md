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

