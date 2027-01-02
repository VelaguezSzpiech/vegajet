---
name: iq1s-no-pruning
description: Pruning DeepSeek IQ1_S to fit fully in VRAM was tested and dropped by the user on 2026-12-25; preferring resident experts is the better option
metadata:
  type: project
---

Dropping experts from IQ1_S (8 % or 17 %) hurts chat; lowering the selection key of experts outside VRAM by 0.1 halved RAM fetches on chat with no measurable loss (one text per type). The user closed the work on 2026-12-25; the switch was not built into the engine, and the 8-bit and 4-bit rounding tests were left out.

**Why:** RAM offload costs only a few percent today, and quality on chat matters.
**How to apply:** do not resume pruning or rounding unasked. If RAM waits limit speed later, start from `/srv/dev/projects/ds41-iq1m/noram/REPORT.md`. Related: [[ds41-iq1m-engine]], [[ds41-drop-pruned]].
