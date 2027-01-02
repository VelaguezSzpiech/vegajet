---
name: vegajet-shared-parts
description: Shared engine code branch since 2026-12-28 - where it is, what is in it, next step is moving one engine onto it
metadata:
  type: project
---

Step 6 of the plan ([[vj-shared-workflow]]): local branch `shared/engines-base` of `vegajet-universal`, worktree `/srv/dev-bulk/builds/vj-shared/src`, overview `docs/SHARED_PARTS.md` there. Not pushed. The live Qwen4 runs on it since 2026-12-29 (`4fb9f5e5-swarm-ablit`, branch `qwen4/shared`, `/srv/dev/projects/qwen4-race/shared`): same words and speed on the cards, live test PASS; rollback `8b0dc9d6-swarm-ablit-thermal`.
**Why:** the owner wants shared infrastructure for all engines; porting Qwen4 onto the universal engine itself is stopped (about half the speed).
**How to apply:** new engines start from this branch. Next is Nano, in the Nano session; ask before touching live installs. Kernel shapes: `vj shapes` gives a shortlist, the cards decide. The owner likes cheap Sonnet subagents for self-contained pieces (said 2026-12-28).
