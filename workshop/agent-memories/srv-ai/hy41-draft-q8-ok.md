---
name: hy41-draft-q8-ok
description: User yes 2026-12-25, the Hy4.1 draft model may use Q8_0 weights; main model unchanged
metadata:
  type: project
---
The user allowed 8-bit (Q8_0) weights for the DFly2.1 draft model of the Hy4.1 engine ("Yes, use 8-bit", 2026-12-25).

**Why:** the served text cannot change, because the main model checks every draft; accepted drafts were about the same as with BF16 in a CPU test.
**How to apply:** draft weights only. Any other precision change in decode still needs the user. Prefill products have their own yes: [[hy41-prefill-int8-ok]]. See [[hy41-flash-engine]].
