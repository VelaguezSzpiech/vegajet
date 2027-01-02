---
name: agent-cli
description: How to start headless CLI agents on this workstation (pi, agy, claude, codex, vibe, opencode) as subagents or lanes, with the environment each one needs. Use before launching, resuming or batching CLI workers, or when one fails to log in or find its key.
---

# Headless CLI agents

Use `nano-fast` for 1–4 fast or very long chats and `nano-swarm` for 5–10 parallel chats. Keep Q8 as the default. Choose Turbo only on request. Read [nano-swarm](../nano-swarm/SKILL.md) and the [Nano operating guide](/srv/dev-bulk/builds/m5n/SWARM.md). Check `nano-delegate --status` first. All profiles share port 8137. Leave another user’s server alone. For Fast use `nano-delegate --profile fast`, `pi-nano --profile fast` or `pi-swarm --profile fast`. For Fast Turbo use `--profile fast-turbo`. For the ten-slot server keep the original commands, adding `--turbo` for Turbo.

Which engine does which work is the owner's current order for that project (its `COMMON.md` or `HANDOFF.md`). Give each worker its own `$WORK` folder, a goal, a stop condition, and a deliverable. Unless the project's orders give a lane card access, it stays offline: CPU, compilers and Python only, no `/dev/kfd`, no `gpuq`, no edits in the live source tree.

## Standing limits
- Never run Claude or GPT models through `agy` (owner, 2026-12-24).
- Gemini Neon: one lane by default, on the highest-priority kernel, never more than two agents at once; its quota is tight. How to run it: skill `hillclimb`, `references/neon.md`.
- Start with DeepSeek; escalate a lane to Claude Opus only after 2 diagnosed DeepSeek attempts fail or a bug keeps coming back, unless the project's orders say otherwise.
- Claude: `--model opus --effort medium` unless the owner says otherwise.

## Unattended lanes
Give the round command below to the supervisor of the skill `hillclimb` (`supervise.py add`), with a second engine as fallback. It handles timeouts, quota resets, crashes and reboots; do not write another restart loop.

## Commands
```bash
pi -p --no-session --model opencode-go/deepseek-v4.1-flash --thinking high "$(cat "$WORK/prompt.txt")" </dev/null > "$WORK/pi.log" 2>&1
```

agy (Gemini; `-p` takes the prompt as its value, so it goes last):
```bash
agy --model gemini-4-neon-medium --add-dir "$WORK" -p "$(cat "$WORK/prompt.txt")" > "$WORK/agy.log" 2>&1
```

claude:
```bash
env HOME=$HOME claude -p --model opus --effort medium --dangerously-skip-permissions "$(cat "$WORK/prompt.txt")" > "$WORK/opus.log" 2>&1
```

vibe (DeepSeek; without the three variables it fails with `Missing MISTRAL_API_KEY`; no `--time-limit`; resume with `vibe -c`):
```bash
env HOME=$HOME XDG_RUNTIME_DIR="/run/user/$(id -u)"[quote removed]"unix:path=/run/user/$(id -u)/bus"[quote removed]"$WORK" --prompt-file "$WORK/prompt.txt" > "$WORK/vibe.log" 2>&1
```

The opencode CLI and `pi` hold different OpenCode Go keys, so one can work while the other returns `429 GoUsageLimitError` (weekly reset Monday 00:00 UTC). Never use a `-fast` model variant (owner, 2026-12-26). Try `-m opencode-go/deepseek-v4.1-flash` in the command below, then `-m opencode/deepseek-v4.1-flash-free` (free for a limited time). Do not use "contributor" models on private code; they are free in exchange for training on it.

opencode is not suited to read-only work: `--agent plan` still runs shell commands, and with `bash` and `edit` denied a model tried to get round it by creating an opencode automation that would run the command (tested 2026-12-26). Use `pi --tools read,grep,find,ls` when the agent must not change anything.

opencode (DeepSeek, also when vibe returns 500s):
```bash
cd "$WORK" && env HOME=$HOME $HOME/.opencode/bin/opencode run --auto --archived --standalone "$(cat "$WORK/prompt.txt")" > "$WORK/opencode.log" 2>&1
```

Quota check before a batch:
```bash
env HOME=$HOME timeout 15 claude -p --model opus --effort medium "Reply OK" 2>&1 || true
```

<!-- nano-bug-hunt:begin -->
### Nano for code review

Use Mistral 5 Nano for substantive bug hunts. In the owner’s [Bug Hunt Bench results]($HOME/.agents/skills/nano-swarm/BUG-HUNT.md), Nano high fixed 42.0 of 105 planted bugs and 81.4 unplanted bugs. Max reached 44.3 and 81.7, close to twice the time and API cost. Favor high effort where the interface offers it. These are external results. Give local workers distinct source-backed checks and verify their findings. DeepSeek V4.1 Flash 1214 is a strong independent reviewer for difficult cases. Follow the current project’s routing and GPU rules.
<!-- nano-bug-hunt:end -->
