# Subagents for VegaJet work

Owner's choice, 2026-12-21. It replaces the earlier DeepSeek, Hydrogen and Opus routing.

| Engine | Command | Effort |
|---|---|---|
| Astra | `pi -p --no-session --model openai-codex/gpt-6.3-astra --thinking medium "PROMPT"` | medium |
| Neon | `agy -p --model gemini-4-neon-medium --add-dir DIR "PROMPT"` | medium |

- `openai-codex-2/gpt-6.3-astra` is the second Astra account. Split large batches across both.
- High effort only for a specific hard problem, and tell the owner when you use it.
- No DeepSeek lanes. No new agents unless the owner asked for them (2026-12-22).
- Give each lane a goal, a stop condition and its own directory. Lanes implement and test their best idea, then report results. A ranked list is not a result.
- If one engine keeps failing on a task, change the brief or the engine rather than repeating it.

Brief contents and offline limits: `repo/.agents/skills/vegajet-workflow-and-mri/references/`.
