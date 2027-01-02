# Whole draft step: prefetching eight-wave products mm7l8p

Whole8 MEASURED (work/cards/whole8.log, tokens 7/7 all arms, cards bit-equal):
- cur 4582.3 / 5483.0 us; best6 (sum4+shlds2+mm7l8/mm1l8) 3979.2 / 4673.9 us (-603/-809 vs cur).
- best6+head2 4615.2 / 5305.2 us: head2 REFUTED (+142 head 430 vs 288; pick scan of 4x parts
  one-thread 633 vs 174 us = +459). Dead end: a row-per-wave head needs a parallel pick reduction.
- best6 COST card0 long: mm7l8 1137, mm7l 287 (cols 2816 unsupported), shlds2 433, sum4 371,
  ar 495, mm1l8 423, norm 413, score356, head288, pick174, value85, q70, softmax57.

mm7l8p (ops/kernels/vj_hy41_draft_l.hip): explicit two-stage pipeline of the 8 weight chunks: load
nxt[4] before consuming cur[4]; V unroll_count(4) waited vmcnt(0) after each load (only 1 load in flight),
mm7l had 2. VGPR 50 (<=64), SGPR18, LDS 14336 B, 0 scratch, text 1968 B, strict gate PASS.
Bit-identical to mm7l8 in CPU emulator on all 8 shapes; hy41_fp_check PASS; relL2 <=5.05e-7 vs double.
Forecast: 4674 -> 4424 us (ESTIMATE mm7l8 1137 -> 887, save250). Refuted if <200 us faster at pos2048.

RESULT whole9 (04:30 MEASURED, cards/whole9.log): cur 4581.6/5467.1, best6 3972.1/4673.9, best6+pf 3909.2/4622.6 us.
pf gained 62.9 short / 51.3 long (forecast 250 refuted; kept as whole-step win at both contexts).
Strict stored-row VERIFY whole9 PASS: hidden 1.22e-6 short / 2.03e-6 long, conf <=5.78e-7, limits 2e-5/5e-5.
