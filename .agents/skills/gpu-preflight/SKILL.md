---
name: gpu-preflight
description: Audit a PyTorch training, speech inference or evaluation repository before a scarce GPU session. Test the CPU path and outline a short accelerator check, budget and recovery plan.
---

# Before renting a GPU

Work locally. This preflight does not launch remote jobs, fetch large weights, upload data or change a shared environment.

- Trace a real example from its input through collation, forward pass, metric and output. Inspect the launch entry point before executing it. Use the project's tiny fixture or an in-memory model with the same interface. If no safe dry-run exists, show the minimum change needed or implement it if asked.
- For training, verify shapes, padding, target shift and loss masking. Test a finite loss, gradients reaching the intended parameters, one update and checkpoint reload. Check that validation cannot silently consume training examples. For inference, verify decoding, malformed outputs, stable IDs and a second run with the same settings. Record any skipped check.
- Capture relevant package versions, code revision, model and dataset revisions, seed, storage needs and the command to resume. Keep secrets out of logs. Check for CUDA-only extensions when targeting ROCm. A CPU pass leaves device compatibility untested.
- Give a short first-device probe with expected outputs, a time limit and explicit stop criteria. Measure throughput and peak memory before extrapolating. If the user has a budget, deduct setup and export time, then estimate the maximum run count using measured time. Do not invent prices or throughput.
- Return a table of check, evidence, status and next action. End with one of **blocked**, **ready for a device probe**, or **device probe verified**, and identify what would change the verdict. Include checkpoint, logs, hashes, restore check and shutdown in the handoff.
