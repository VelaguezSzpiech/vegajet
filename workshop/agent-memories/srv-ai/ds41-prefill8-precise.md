---
name: ds41-prefill8-precise
description: DeepSeek prefill uses the 8-bit version with the largest part more precise (user choice 2026-12-25)
metadata:
  type: project
---

User, 2026-12-25 about 19:55: "[quote removed]". For the DeepSeek engine's prefill the chosen version is 8-bit math with the largest shape (o_a 4096) in two planes, called `1fe`, in `/srv/dev/projects/ds41-iq1m` lane clprefill.

**Why:** 8-bit everywhere was just over the quality limit; the more precise version costs little speed (about 927 tok/s calculated).
**How to apply:** finish and test only this version, no work on other 8-bit variants. An earlier note that it was parked was a misreading. See [[ds41-iq1m-engine]] and [[ds41-agent-orders]].
