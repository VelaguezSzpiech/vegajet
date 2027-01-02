---
name: hy41-prefill-int8-ok
description: User approved 8-bit or 16-bit math for Hy4.1 prefill on 2026-12-25 to reach 1,500 tok/s; decode stays as it is
metadata:
  type: project
---

The user said [quote removed] to faster 8-bit or 16-bit math in the Hy4.1 prefill.

**Why:** 32-bit math caps prefill at 1,410 to 1,606 tok/s (DERIVED), realistically 800 to 1,050; the goal is 1,500.

**How to apply:** Only prefill products. Decode, stored weights and cache formats need a new question. Accuracy is judged on the whole model (rule in the project's `COMMON.md`), FP32 stays as a switch. See [[hy41-flash-engine]].
