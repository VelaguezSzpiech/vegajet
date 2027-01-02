# core-real-grids: parallel engram projection and per-format expert grids on the real engine

Baseline MEASURED first10 (arm ffn+dense+slice+site4+early+screen+q8attn, pinned host inputs):
card 10296 us, recording 275 us, rows 64 us, whole 10723 us (93.3 tok/s), short + long exact,
golden PASS after reporting weights_scaled drift.
Changes (both exact per lane synth):
- `engram`: vj_hy41_engram_apply -> vj_hy41_engram_parallel (same args, grid 1x1024, TheRock 7.12
  -ffp-contract=off, 33 VGPR zero spills); synth step9 119->73 us mean rank.
- `grids`: FfnGrid per format: GU groups/slot 18 IQ4_XS, 45 IQ3_S; down groups 60 IQ4_XS, 120 IQ3_S.
  synth step10 +grids saved 199 us short, zero logit relL2, identical tokens.
Forecast DERIVED: 199 + 55 = 254 us saved -> 10723 -> 10471 us whole (refuted if <200 us).
CPU: gatecheck all modules ok; launch cache 4,268,332 launches equal fresh lists for 7 arms;
self-test golden check PASS; engine build PASS. No silent fallback.
