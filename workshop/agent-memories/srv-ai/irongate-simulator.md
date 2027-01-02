---
name: irongate-simulator
description: CPU simulator that forecasts any MI50 kernel from its real .hsaco; path, accuracy (6-8 % since 8a40d2d72d96), limits; use it before any card run
metadata:
  type: reference
---

`/srv/dev/projects/irongate/sim/forecast PROGRAM ARGS...` (README.md beside it) runs a probe unchanged on a simulated MI50: time per kernel, limiting unit, real bit checks. Built 2026-12-25 because the user wants the iron gate to match the physical cards for any model.

- Mean error 4.7 % (worst 15 %) on 32 kernel measurements not used for tuning, 10.8 % (worst 28 %, nearly always too fast) in a blind test on 126 others; differences between two versions good to about 3 %.
- `engine.py TRACE.tsv MODULE_DIR` compares a whole traced step with it. The gate of the DeepSeek engine takes its results in the part field `simulated`.
- It pauses itself while a run holds two or more cards (`SIM_NOPAUSE=1` switches that off), because CPU load spoils step timings.

**How to apply:** try kernel variants there and send only the best one to the cards. A forecast is never reported as a speed. See [[irongate-loop-skill]], [[no-small-gpu-tests]], [[ds41-iq1m-engine]].

Lessons from 2026-12-25 (Hy4.1): (1) use the addresses of the REAL launch list; made-up ones gave 240 us for a change whose real list gives 63 and whose measured gain was 88 to 102. (2) The simulator assumes 966 GB/s of card memory; IQ4_XS gate/up and the attention output fit about 776 GB/s (`par={'dram':450.}`, fitted, not measured on its own), so run kernels that mostly read memory a second time with it. (3) Polls and groups that wait inside a launch are not counted; three joins lost on the cards. (4) Gains from less latency at the start of a launch often do not arrive.
