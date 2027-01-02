# Iron Rule Proof: xdown-down6-v3 (lanes=columns, 24 x floats in registers)

Goal: Down+Combine IQ1_S for the 6-row step, 36 one-row slots. Old hs50 one-row M1 Down
169.48 us (`main/work/t61/xd2.log:129`, 34 VGPR, 4096 B LDS, 320 WGs, 1280 waves, 80 static
instructions per block for 4 rows). My v1 (380.47 us) and v2 (189.88 us, `work/cards/down6-v2-c.log`)
are recorded in `proofs/xdown-down6-v1/PROOF.md`; v2 has 640 waves/47 VGPR and per-slot
LDS token updates. UPDATE 50 instruction table: ALU and LDS both count (x from LDS per weight
costs twice the FMAs); this kernel reads no x inside the row loop.

## Structure
- WG covers 32 hidden rows (160 active WGs of the frozen 640-WG grid; 640 waves total).
- 4 waves split the flattened (task, row) logical slots: wave `w` handles slots `s & 3 == w`.
- Each wave has two 32-lane halfwaves; each halfwave owns 16 output rows (`h*16 + r`) and
  all 768 input columns: lane t holds its 24 IQ1_S columns (8 per block, x0/x1/x2) in
  registers once per slot. `n==3` (resident inter=768) is the fast path; other widths use
  the same arithmetic block-by-block. `dp` is one 32-row ScalarStream per task, weight row
  offset `(h*16+r)*stride`, fields per block; `lookup/eval` copy the exact M1 arithmetic.
- Per row-pair (one row per halfwave) across 3 blocks: fields+lookup+eval, then `sum32`
  once and lane-0 adds `weight*dot` into LDS `tacc[tok][row_local]` (6*32 floats = 768 B;
  one barrier at start and one before the 192 output writes). No per-task barriers.

## Floors and forecast
- Weight bytes floor: 36 slots *768,000 B = 27.65 MB / 862 GB/s = **32.1 us**.
- FMA floor: 141.6 M MAC / 6.62e12 = **21.4 us**.
- Old static 80 inst per 4-row block; v2 158 inst per 8-row block; v3 core 17 inst per
  2-row block (fields 3 + lookup 6 + eval 8) for x in registers, 32 rows per slot per wave
  => x loaded once per WG per slot (160*36*3 KiB = 17.7 MB L2 vs 141.6 MB old, 11 us).
- Forecast 135 us on 36 one-row slots (issue/stall allowance), saving 34.5 us on 26/40
  layers = 22.4 us/layer averaged, priced conservatively at 22.0 us/layer
  (`layer_overhead_us 2730.4 -> 2708.4`; ram-prove 20677.31 -> 20532.98 us/tok).

## Refuted if
relL2 >= 1e-6 vs exact FP32 reference, spills/scratch >0, >48 VGPR, or IQ1_S 36-slot Down
above 147 us (saving <22 us/layer averaged). If >147, correct the issue/stall model before
the next variant and record the measurement here.
