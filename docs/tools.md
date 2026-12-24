# Shared research tools

Open Marwari-Voice-Agent as the project root in a fresh session. Codex and Antigravity use `.agents/skills`. Claude Code follows links in `.claude/skills`. On Linux these links are relative to this repository. Read [AGENTS.md](../AGENTS.md) and [STATUS.md](../STATUS.md) when resuming.

| Toolkit | Local setup | Example task |
| --- | --- | --- |
| Superpowers | 15 shared skills from the Antigravity partner package 7.0.2-agy.a9b6a98c | Use systematic-debugging to reproduce an intermittent failure. |
| [Lab Rat](https://github.com/fcakyon/labrat/tree/64aeccabc8428088040c210c8372ac0068aba667/plugin) | 11 shared skills, version 2.3.0 | Use experiment-design to challenge a comparison with uneven data coverage. |
| [Hugging Face](https://github.com/huggingface/skills/tree/a36995947892afcd42e27f168c9d9962f54ff273/skills) | hf-cli, hf-mem, huggingface-datasets, huggingface-papers, huggingface-gradio | Estimate memory for an inference batch. |
| Context7 | Antigravity plugin 1.0.1 and project MCP configuration for Claude Code and Codex | Check a public library API against its installed version. |
| Scientific Literature | Antigravity plugin 1.1.0 with 19 skills | Search arXiv and OpenAlex for public papers and check citations. |

The engineering and research packages supply portable skills without startup hooks, outbound notifications or permission changes. Additional tools are local to this installation. Third-party bundles, dependency environments and their generated links are ignored by Git. The project skills and their tests are self-contained.

For a fresh Ubuntu install, use the Antigravity marketplace archives for Superpowers (partner), Scientific Literature (official) and Context7 (partner). Put the latter two at `.agents/plugins/<plugin-name>`. Copy each Superpowers and Lab Rat skill directory and the selected Hugging Face skill directories into `.agents/skills`, keeping licenses. Link each from `.claude/skills/<name>` to `../../.agents/skills/<name>`. For the literature tools, read `.agents/plugins/scientific-literature/skills/literature_search_arxiv/SKILL.md` or `literature_search_openalex/SKILL.md` in the same directory. Claude has direct links for both.

Lab Rat's optional paper search executable lives at `.agents/tools/bin/paper-search`. To recreate that isolated environment with uv from the repository root, run

```bash
UV_TOOL_DIR="$PWD/.agents/tools/uv" UV_TOOL_BIN_DIR="$PWD/.agents/tools/bin" \
  uv tool install 'git+https://github.com/fcakyon/paper-search-cli@e8d26fea468d942abc22e35ad72692aa5057cac7'
```

## Handoffs

Use one editor for each file. Keep work in this checkout and give each reviewer the precise public question they need. Antigravity can explore approaches, Codex can test implementations, and Claude can critique assumptions. This is a suggested division of work. Each assistant can work independently.

A local preview from Codex uses

```bash
python3 .agents/skills/research-relay/scripts/relay.py --skip codex --kind research --review "How could missing speaker IDs bias validation?"
```

The first recipient drafts an answer, the second sees the question and draft. The preview sends nothing. For a standalone shell demo use `--demo` alone. The relay sends only selected text and earlier answers on explicit live runs. It does not sync files, chats, plan limits or subscription balances. Skip the host and any unauthorized providers. Use [Research Relay](../.agents/skills/research-relay/SKILL.md) for the detailed procedure.
