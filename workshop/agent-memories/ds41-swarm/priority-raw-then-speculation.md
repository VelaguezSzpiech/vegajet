---
name: priority-raw-then-speculation
description: Priority order set 2026-12-22 - raw decode speed first, then speculation; usability work waits
metadata:
  type: feedback
---
On 2026-12-22 the user put raw speed first and better speculation second. Making the server usable (tool calls, answer limits) waits until they ask.
**Why:** they care about speed for now, not daily use.
**How to apply:** order DeepSeek work this way; no new agents unless asked; end each step with a real measurement. See [[raw-decode-goal-200]], [[top-model-deepseek-ram-offload]].
