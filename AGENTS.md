# Marwari Voice Agent

Start with [STATUS.md](STATUS.md) for current evidence and next steps. Before architectural changes read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) and [decisions](docs/decisions.md). The existing implementation, current user choices and measured results take precedence over archived plans and generic skill examples.

- Keep the six existing intents and flat slots in `src/slm/sft_gemma.py`. Preserve the `<tool_call>` and `<reply>` boundaries. Use `mandi`, `crop` and `day` for applicable price requests. Adapt evaluation to the project's interface.
- Teach new ML operations through a small numerical derivation, tensor shapes, memory costs and a CPU check. Ask one or two applied questions before moving to a training library.
- Use `.venv/bin/python -m pytest -q` locally. Use temporary outputs for smoke tests. Check real speaker identity before claiming a speaker-disjoint split. Keep original Marwari and Rajasthani labels visible. Reserve the gold recordings for evaluation.
- A request to review progress does not authorize preparing datasets or starting recordings. Get explicit authorization for live handoffs, publishing, remote training, public recording links and uploads. Keep keys, audio, restricted data and private conversations local. Use public queries only for remote documentation or literature tools.
- Preserve existing edits. One assistant edits a given file at a time. For completed work record the command, evidence, limitations and next action in STATUS.md. Record changed research choices in docs/decisions.md.
- **Cross-chat sync (main chats, `/btw` side chats, Codex, Claude):** Before proposing or repeating an external action (HF upload, external audit, GPU run, git push, recording studio), run `.venv/bin/python scripts/sync_state.py status` and check `STATUS.md`. Immediately after completing an external action or audit in any chat (including `/btw` side chats), log one immutable gitignored event via `.venv/bin/python scripts/sync_state.py log --source <main|side|claude|codex> --kind <audit|hf_push|recording|gpu|git|decision|note> --summary "<one line>" [--artifact <path>]` and save standalone review reports under `.agent_sync/reviews/`. Keep `STATUS.md` and tracked code single-writer in the main chat.
- **Active GPU droplet timestamps:** During any live cloud GPU droplet session (such as AMD MI300X), begin every reply with the current IST wall-clock time and elapsed droplet runtime (for example, `[19:15 IST | droplet elapsed: 12m]`) so billing time is visible at a glance.

## Tools

Use project skills under `.agents/skills/`. Choose torch-viva for lessons, paper-to-test for a paper, gpu-preflight before a GPU run, speech-eval for paired predictions and research-relay for explicitly requested handoffs. See [tool setup](docs/tools.md) for the five optional toolkits and their entry points. Prefer existing project conventions if a third-party workflow suggests incompatible changes.
