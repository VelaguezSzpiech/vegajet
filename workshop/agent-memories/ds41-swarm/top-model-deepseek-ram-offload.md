---
name: top-model-deepseek-ram-offload
description: Decided 2026-12-22 - keep and optimize our pruned DeepSeek V4.1 Flash; switch to a full model with RAM offload only if the test against the original shows bad damage
metadata:
  type: project
---
Plan from 2026-12-22: keep our current DeepSeek (no RAM offload, no new model) unless the test against the original shows it is badly damaged. Rule given to the user: about 90%+ same top word = keep; clearly below = retire it and move to a full model with RAM offload; close = run a ready-made version through the same test.
**Why:** the user rejected an in-between hybrid (ours plus some experts in RAM); the model is already heavily modified.
**How to apply:** result lands in math_engine_workers/w8_original_teacher/score_original.json. Three tiers wanted: DeepSeek (top), Mistral 5 Nano (medium, other session), a small model for subagent swarms. See [[raw-decode-goal-200]], [[one-official-benchmark]], [[priority-raw-then-speculation]].

**Update 2026-12-22:** the test came out at 82.8% same top word (83.7% on the CPU without our engine), below the bar. The user agreed to this order: first finish the Engram speed fixes, the guessing-head comparison and one final engine on the current model, then plan the replacement with a full DeepSeek with RAM offload. Do not retire or delete the current model without the user's word.
