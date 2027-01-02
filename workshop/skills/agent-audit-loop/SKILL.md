---
name: agent-audit-loop
description: Independent review of work built by a subagent before it is merged or run on the cards. Use after a builder reports a kernel, engine change or harness as finished.
---

# Independent audit

For HY4.1 Flash, check the original receipt, matched regime and observer before accepting a speed claim. See [Pi setup and measured results](../vegajet/references/hy41.md).

A builder's own report has been wrong here before: a run was called clean although it ended in a queue quarantine. Have someone other than the builder check work that will be merged or will use a GPU lease.

The auditor gets read-only access to the output and the requirement, not the builder's conclusions, and:
- reruns the tests and adds one input that must fail
- checks the real wiring end to end: flag, guard, dispatch, manifest, bench arm
- for kernels, runs the strict gate and the Iron Rule compiler gate
- compares every claimed number with the raw log
- writes `AUDIT.md` with blockers (P0), serious defects (P1), minor points (P2) and a last line `VERDICT: PASS` or `VERDICT: FAIL`

Fix P0 and P1 findings, then audit the fix. When a failure repeats, let the auditor pick a new counterexample or an independent method. Escalate decisions that require the owner. P2 findings do not block.

Which engine and effort audits follows the current order for that project (its `COMMON.md` or `HANDOFF.md`).

## Review scope for camera analysis


## Local Nano workers

For 1–4 interactive workers, default to `nano-vibe-fast` and `nano-vibe-worker` through Vibe CLI; for 5–10 parallel batches, keep `nano-swarm` with `nano-delegate`. Choose Q8 or standard Turbo for the task. Reuse a compatible warm profile when practical. Direct Nano defaults to Q8 and nano-loop defaults to Turbo. Honor explicit settings. Vibe workers default to `--thinking max`; direct delegates default to `--effort max`. Check `nano-delegate --status` first. All profiles share port 8137. Leave another user’s server alone. Do not default to `pi-nano` or `pi-swarm`. Fast Turbo uses `nano-vibe-fast-turbo` with a matching `fast-turbo` worker config header; it passed a real-Vibe/mock-provider wire run, but live GPU Fast Turbo was not verified in the hardening pass. Turbo-Max, Concise, Heretic and other variants are direct-delegate-only. For the ten-slot server keep the original direct commands, adding `--turbo` for Turbo. See the [Vibe worker guide](../nano-swarm/references/vibe-workers.md) and the [legacy Nano operating guide](/srv/dev-bulk/builds/m5n/SWARM.md).

<!-- nano-bug-hunt:begin -->
### Nano for code review

Use Mistral 5 Nano for substantive bug hunts. In the owner’s [Bug Hunt Bench results]($HOME/.agents/skills/nano-swarm/BUG-HUNT.md), Nano high fixed 42.0 of 105 planted bugs and 81.4 unplanted bugs. Max reached 44.3 and 81.7, close to twice the time and API cost. Favor high effort where the interface offers it. These are external results. Give local workers distinct source-backed checks and verify their findings. DeepSeek V4.1 Flash 1214 is a strong independent reviewer for difficult cases. Follow the current project’s routing and GPU rules.
<!-- nano-bug-hunt:end -->
