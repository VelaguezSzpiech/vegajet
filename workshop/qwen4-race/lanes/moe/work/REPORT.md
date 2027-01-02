# Lane moe — no production change (branch 8926221d clean); CONTINUE
## Count at the top (DERIVED, real routes; work/COUNT.md, work/count11.log)
- 30 rows: 74.67 distinct experts/layer; tasks T4 97.81, T8 79.65, T16 75.04, T32 74.67.
  cap8 payload 2924 MB/step, unique 2602 MB; card-1 floor 3473 -> 3091 us at 842 GB/s.
- 16 rows: 56.39 distinct; T4 62.61, T8 56.95, T16 56.39; 2046 -> 1976 MB; 2429 -> 2346 us.
- 64 rows (4x16): 98.32 distinct; T4 203.46, T8 164.23, T16 153.47, T32 152.49.
  Dense read floor 0.65 ms; expert floor 3.1 to 3.5 ms. T16 recovers only ~0.2 ms floor at 30,
  T32 ~0.38 ms.
## Dense baseline (MEASURED 118K 30 chats; FORECAST model d6476e8ccf61)
- set_rows linear in [3072,1536,12,12] M30: 48.1 us/launch (FORECAST 48.85; 16 chats 31.85).
- out_rows linear out 2048x1536/1280 M30: 30.2 us measured (FORECAST 26.99/26.57; M16 16.48/16.01).
  full in set_rows 48.4 us; full out full_pipe 29.2 us.
- Read floors/step: linear in 351, linear out 116, full in 132, full out 52 us.
- Trace set_rows: VALU floor 31.4 us (1322 VALU/wave, 290x8 waves; arithm busy 65% of 48.9),
  231 SALU, 156 LDS, 180 waitcnt; staging global waits 14.7k cycles/wave; 18.5 MB L2 restaging.
## What was tested (all FORECAST; production source unchanged, clean 8926221d)
- Round 8-14: prefetch row_sum8 pf2 VGPR41 -> 2 groups set61.13; early-scale VGPR39 set50.93;
  loader wave set54.59/out29.06; row_sum4 t2 set55.88; nosched+nofore out25.62 but VGPR45;
  ix set48.27 (-1.2%), out27.37; grid30 bundle MEASURED 19.91->19.82 ms at30 (noise), reverted.
## Round 15 dense structural tests (FORECAST old vs new same simulator; work/dexp_r15.log)
- Tile4 double-buffer prefetch row_sum8 + early scale store (VGPR39, 3 groups):
  set 48.85 -> 51.47 us M30 (M16 31.85 -> 31.40); out 26.99 -> 27.33; full-in 55.54 -> 57.26.
  Global scales in compute (VGPR39,3grp) 48.85 -> 69.10; live scale reg VGPR41 (2grp) -> 61.09.
- Row_sum4 tile4 double-buffer full x+scale prefetch (VGPR36, 3 groups): set 52.39 (M16 33.23),
  out W9 29.92 vs 26.99; delayed scale VGPR37 set 54.46. Hiding x does not lift arithmetic busy
  above ~65%: dependency/barrier stalls dominate, not staging latency.
- Occupancy-4: row_sum4 single-buffer tile4 VGPR31 LDS9KB (4 groups, 8 waves/SIMD) set 54.64
  (M16 36.77), out W8 32.03 vs 26.99. Extra row_sum4 reduction (+2.9 us) and 2x barriers cancel
  the occupancy gain. Row_sum8 single tile4 VGPR35 LDS9KB W7 4grp (7/SIMD) set 53.99, out 30.50;
  W8 set 53.97. Half-prefetch tile8 VGPR40 (x low hidden): set 49.49 (M16 34.62), out W9 27.81
  (2 groups) / W8 29.04 vs 26.99. No variant beats old at M30; parked, no card run.
## Occupancy / lower-bound conclusion
- Effective VGPR rounds to 4: W8/block8 needs <=40 for 3 groups (24 waves), <=32 for 4 (32 waves).
  row_sum8 base 36 fits 3 groups; adding prefetch regs exceeds 40. row_sum4 fits 31 but adds VALU.
- Dense VALU near minimum (16 dot4 + 12 scale/cvt/fma + reduction per token); 8 waves/SIMD still
  shows ~63% arithmetic busy due to LDS/barrier dependencies, so occupancy alone does not pay.
- Expert actual up+down ~4.8 ms vs exact read floor 3.1-3.5 ms; quant+reduce+plan ~0.44 ms
  (fusion ceiling ~0.29 ms). Next: fuse moe_reduce into site/hc combine + quant planning bundle
  only if combined forecast clears 0.35 ms; otherwise dense needs new reduction/arithmetic cut.
## Round 12 MEASURED card run (ab_1226-221731.log, short)
- Bundle MOE_GRID=1 + MOE_SIX=1 + MOE_PAIR=1 vs baseline, 21,874 tokens EXACT 0 differ.
  First off arm 107,987 disk reads discarded. Clean: 30 chats 19.91 -> 19.82 ms (-0.09 noise);
  16 chats 13.89 -> 13.88 (-0.01). Reverted a3f1c4af; branch 8926221d.
- Logs/probes: work/dense_exp.cpp, work/dexp_*.log, work/pf_t.cpp, work/dexp_r15.log, work/COUNT.md.
