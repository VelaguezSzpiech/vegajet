---
description: Turn the advisor (Astra or Fable) on or off for this Claude Code session
argument-hint: 'astra | fable | off | status'
allowed-tools: Bash(python3:*)
---

The user ran `/advisor $ARGUMENTS`.

Run this and nothing else:

```bash
python3 "$HOME/.claude/hooks/astra-advisor.py" --set "$ARGUMENTS" "${CLAUDE_SESSION_ID}"
```

Return the command's stdout verbatim. Do not add commentary. Do not call the
advisor yourself; the Stop hook does that on each turn once it is enabled.
