---
description: Ask Astra (Codex gpt-6-astra, medium effort) to review the latest turn
argument-hint: '[optional focus, e.g. "check the migration for data loss"]'
allowed-tools: Bash(python3:*)
---

Run:

```bash
python3 "$HOME/.claude/hooks/astra-advisor.py" --last "$ARGUMENTS"
```

Return the command's stdout verbatim, exactly as-is. Do not add commentary,
do not paraphrase, and do not act on the concerns unless the user asks you to.
