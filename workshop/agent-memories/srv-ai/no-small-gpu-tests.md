---
name: no-small-gpu-tests
description: User rule 2026-12-25, GPU time only for runs that matter, no tiny tests
metadata:
  type: feedback
---
Use the MI50 cards for whole-model runs and for tests that decide at least 200 us per step, not for tiny tests.

**Why:** the user said on 2026-12-25 "[quote removed]"; the shared queue is the bottleneck.
**How to apply:** prove on the CPU, bundle variants into one load, withdraw own waiting jobs that newer results have made pointless. Enforced in `card.sh` of hy41-flash. See [[hy41-flash-engine]], [[irongate-loop-skill]], [[agent-workflow-lessons]].
