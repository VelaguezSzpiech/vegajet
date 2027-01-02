---
name: agent-cli
description: How to start headless CLI agents on this workstation (pi, agy, claude, codex, vibe, opencode) as subagents or lanes, with required env and standing limits. Use before launching, resuming, or batching CLI workers.
---

# Headless CLI Agents

For HY4.1 Flash, select a healthy local endpoint with `pi-hy41` or `/hy41` in Pi, and toggle reasoning live with `/effort max|high|medium|low|off` (default `max`). For local multi-model swarming (`hy41-delegate`, `nano-delegate`, `qwen4-delegate`, `swarm-router`), see skill `local-swarm` and [HY4.1 setup](../vegajet/references/hy41.md).

Give every worker its own `$WORK` folder, goal, stop condition, and deliverable. Unless project orders grant card access, workers stay offline (CPU/compilers/Python only; no `/dev/kfd`, no `gpuq`, no edits in live source trees). For local Mistral 5 Nano workers, use skill `nano-swarm`.

Give the worker the desired outcome, relevant evidence and any real boundaries. Let it choose the implementation, tests and order of work within that scope. Invite a reasoned disagreement if the original plan looks wrong.

## Standing Limits

For delegated work, use Helium wherever Hydrogen would have been used. Do not start or resume Hydrogen workers. With `agy`, select `--model 'Gemini Helium (High)'`.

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

## Shared harness configuration

Edit workstation guidance in `$HOME/.agents/AGENTS.md` and skills under `$HOME/.agents/skills`. After adding skills or changing the worker policy, run `sync-harnesses` to preview missing links and managed sections. Run `sync-harnesses --apply` to refresh them, then rerun the check. It preserves conflicting files and backs up edited profile text under `~/.local/state/harness-sync` in the main account. Check a fresh session if a harness caches its catalog.

## Reference (load only when needed)
All CLI flags (`agy`, `claude`, `vibe`, `opencode`, `pi`) and quota checks: [references/commands.md](references/commands.md).
