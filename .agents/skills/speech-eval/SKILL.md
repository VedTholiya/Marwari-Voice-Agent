---
name: speech-eval
description: Check paired clean and ASR tool-call predictions using the existing Marwari farmer agent intent and slot schema.
---

# Compare tool decisions

Use the project schema in `src/slm/sft_gemma.py`. Input is one JSON object per line with a unique `id`, an answerable `gold` action, and the `clean` and `asr` predictions. Use each parsed tool call as a flat object, such as `{"intent":"mandi_price","mandi":"nagaur","crop":"jeera","day":"today"}`. Compare the same model and settings on both transcripts. Keep the gold action fixed.

Pass null for a failed parse. Validate required slots before passing a prediction. The scorer compares exact keys, values and types. It counts `clarify` as asking and `out_of_scope` as declining. Score truly ambiguous or out-of-scope originals separately. Keep unanswered and invalid cases in the denominator. Never execute predicted tools.

Run `python3 .agents/skills/speech-eval/scripts/score_pairs.py PATH.jsonl` from the project root. The bundled historical [demo](examples/demo.jsonl) uses the older name/arguments format for a synthetic check only. Use a single format within a pair.

Report lost and recovered IDs, correct calls / all requests, attempted calls / all requests, wrong calls / attempts, invalid predictions and latency. Risk is undefined for zero attempts. Compare similar coverage, check shared errors, and keep private recordings and evaluation logs local.
