---
name: one-official-benchmark
description: Quote speeds only from math_engine/docs/BENCHMARKS.md; standard raw decode is 66 tok/s measured
metadata:
  type: feedback
---
Quote DeepSeek speeds only from `/srv/dev-bulk/vj-ds41-swarm/math_engine/docs/BENCHMARKS.md`. Standard raw decode (T3, no guessing ahead, mean of 6 runs) was 66 tok/s on 2026-12-21.

**Why:** the user was "eternally confused" by many raw numbers between 60 and 80 that came from different flags, best runs and predictions.
**How to apply:** give one number, say measured or predicted, compare new kernels to standard T3 back to back, never use a best run as headline. Update that file when a live result changes it. See [[raw-decode-goal-200]].
