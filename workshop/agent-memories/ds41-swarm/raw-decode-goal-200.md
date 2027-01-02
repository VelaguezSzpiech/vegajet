---
name: raw-decode-goal-200
description: Owner's target for DS41 on 3x MI50 is 200+ tok/s raw M=1 decode; idea loops should not spend effort on MTP
metadata:
  type: project
---

On 2026-12-21 the user set the idea-loop goal to 200+ tok/s RAW decode (M=1, no speculation) and told it to skip MTP.

**Why:** the user cares about everyday, non-repeating use, where speculation helps little (new prose about 72 tok/s vs raw 65-68), and sees HBM2 efficiency, not bandwidth, as the biggest return.
**How to apply:** aim Iron Rule idea loops at <= 5.0 ms/token raw; keep lossless and bounded-quality (Q2) scoreboards separate; never quote warm-replay figures as everyday speed. See [[subagents-astra-neon-medium]].
