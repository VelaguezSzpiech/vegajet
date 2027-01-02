---
name: agent-cli
description: How to start headless CLI agents on this workstation (pi, agy, claude, codex, vibe, opencode) as subagents or lanes, with required env and standing limits. Use before launching, resuming, or batching CLI workers.
---

# Headless CLI Agents

Give every worker its own `$WORK` folder, goal, stop condition, and deliverable. Unless project orders grant card access, workers stay offline (CPU/compilers/Python only; no `/dev/kfd`, no `gpuq`, no edits in live source trees). For local Mistral 5 Nano workers, use skill `nano-swarm`.

## Standing Limits
- Never run Claude or GPT models through `agy` (owner, 2026-12-24).
- Never use `-fast` model variants or "contributor" models on private code.
- Start with DeepSeek (`opencode` / `pi`); escalate to Claude Opus (`--model opus --effort medium`) only after 2 diagnosed DeepSeek misses unless project orders say otherwise.
- Gemini Neon: max 1 lane by default (never >2; tight quota). See `hillclimb/references/neon.md`.
- For strict read-only audits use `pi --tools read,grep,find,ls` (not `opencode`).
- For unattended self-healing rounds, wrap commands in `hillclimb`'s `supervise.py add` instead of custom loops.

## Quick Launch
```bash
# DeepSeek via opencode (free tier, <=3 concurrent standalone workers):
cd "$WORK" && env HOME=$HOME $HOME/.opencode/bin/opencode run --auto --archived --standalone -m opencode/deepseek-v4.1-flash-free "$(cat "$WORK/prompt.txt")" </dev/null > "$WORK/opencode.log" 2>&1
# DeepSeek via pi:
pi -p --no-session --model opencode-go/deepseek-v4.1-flash --thinking high "$(cat "$WORK/prompt.txt")" </dev/null > "$WORK/pi.log" 2>&1
```

## Reference (load only when needed)
All CLI flags (`agy`, `claude`, `vibe`, `opencode`, `pi`) and quota checks: [references/commands.md](references/commands.md).
