---
name: subagents-astra-neon-medium
description: Which subagent engines and thinking level to use for DS41/MI50 work, and the forced Iron Rule loop
metadata:
  type: feedback
---

Use only Astra and Neon subagents, at medium thinking. High thinking only in very specific cases. No DeepSeek lanes, although the 2026-12-21 handoff doc names DeepSeek as the default. Subagents must use the Iron Rule ("iron gate") as forced verification: generate many ideas, test each against the engine, and keep iterating until a specific goal is reached.

**Why:** the user said so on 2026-12-21 (by voice), overriding the handoff.
**How to apply:** Run subagents in Pi, not the `codex` CLI (user, 2026-12-22). Astra = `pi -p --provider openai-codex --model gpt-6.3-astra --thinking medium`; Pi has two Codex providers, `openai-codex` and `openai-codex-2`: if one is at its limit, switch to the other. Neon = `agy --model gemini-4-neon-medium`. Give every loop an explicit goal and stop condition, and name any use of high thinking to the user.
