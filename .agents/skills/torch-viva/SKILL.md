---
name: torch-viva
description: Run an interactive PyTorch oral exam or first-principles lesson on one model operation, including tensor shapes, a prediction and a tiny numerical check.
---

# Explain one operation

Use a concrete function from the user's repo when available. For an unscoped speech-model lesson, use the next-token loss for a sequence containing a prompt, an answer and padding.

1. Name axes, shapes, dtypes and one invariant. Derive the math on a tiny example before using its library abstraction. State where shifting happens and who applies it if discussing causal language models.
2. Ask the learner for one checkable prediction, such as which positions contribute to the loss or how a mistaken broadcast changes the result. In interactive mode, pause for their answer. If a complete worked solution was requested, show the answer after the question.
3. Check the prediction using the smallest CPU example. Compare a manual expression and its library equivalent with a tolerance. Say which values are measured and which are illustrative. Explain the simplest counterexample to a mistaken assumption.
4. Finish with a transfer question connecting the operation to real experiment failure, memory or latency. If the user is practising implementation, give them the core function to write and supply the tests and hints.
