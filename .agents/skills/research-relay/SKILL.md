---
name: research-relay
description: Preview or explicitly route a public research question from the current assistant to another CLI for a draft or review.
---

# Research Relay

Use [relay.py](scripts/relay.py) in a local terminal. Preview first. The host is the assistant currently helping the user. Skip that host and exclude every provider outside the user's authorization, including fallbacks.

| Host | Required argument |
| --- | --- |
| Antigravity | `--skip agy` |
| Codex | `--skip codex` |
| Claude Code | `--skip claude` |

When the host is unclear, limit use to a preview. A two-provider review passes the draft to the reviewer. A single recipient requires two skip flags. Reserve `--team` for a human running the script independently in a terminal.

For example, from Codex in the project root, preview an Antigravity draft and a Claude critique.

```bash
python3 .agents/skills/research-relay/scripts/relay.py --skip codex --kind research --review - <<'QUESTION'
How would you test for repeated speakers when some IDs are missing?
QUESTION
```

Use exact public text designated by the user via standard input. Keep private files, voice recordings, raw transcripts, hidden context, chat history and credentials out of prompts. Add `--run` only on explicit live authorization covering the question and recipients. If any stage fails, report the partial result and stop. Treat responses as suggestions. Explain disagreements and give one testable next step. No code changes or remote jobs as part of a relay.
