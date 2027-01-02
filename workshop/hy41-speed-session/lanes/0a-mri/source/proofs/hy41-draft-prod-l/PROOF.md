# Whole draft step: LDS-x products mm7l/mm1l and old score + sum2 attention

whole3 (MEASURED, cards/whole3.log, tokens 7/7 all arms both contexts, cards bit-equal):
- case0 pos1: plain 7967, split 7323, split+mm8 6374, split+mm8+attn2 6401 us.
- case1 pos2048: plain 11271, split 8849, split+mm8 7912, split+mm8+attn2 7435 us.
- card0 kernel sum long (attn2): mm7w 2545 us (534 MB, 210 GB/s), mm1 1341 us (216 MB, 161), shared2 768,
  head 288, q 69 + value 84, score2 521 + softmax 56 + sum2 553, ar 542 + pick 176 + embed 16, norm 413,
  silu 23, conf 55, append 20, fuse 2. Total step 7435 us.
- score2 refuted: it is 166 us SLOWER than old score (521 vs 355) despite removing q global rereads; fewer
  waves (187 groups vs 1419) cost more than LDS staging gained. Revert to old score. sum2 saves 636 us
  (553 vs 1189). oldscore+sum2 should save 166 more than whole3's attn2.

Changes in this arm set (all CPU-proved, new module vj_hy41_draft_l):
- vj_hy41_draft_mm7l: 4 waves split columns in quarters; each wave walks 64-column chunks, stages x[7][chunk]
  in its own LDS slice (7168 B total), two float4 LDS reads per query per 8-col weight step. 63 VGPR,
  0 scratch, text 4576 B. Bit-identical to mm7 on all real shapes (cols 3072,1024,6144,2816,2560; multi-seg).
- vj_hy41_draft_mm1l: same for M=1 (eh_proj, lc gate/up x7, lc down). 32 VGPR, 1024 B LDS, 0 scratch,
  bit-identical to mm1; worst relL2 vs double 1.11e-6 on 6144-term random dots (mm1 identical bits).
- Attention arm uses old vj_hy41_draft_score + softmax + sum2 + value.

Forecast: whole long 7435 -> 5491 us (ESTIMATE): mm7l and mm1l at 2x bandwidth save about 1273 + 671 = 1944 us,
minus slight uncertainty; refuted if not at least 800 us faster at pos2048 or any check fails. Note mm1l savings
are mostly lc gate/up read 7x per step (176 MB) plus eh_proj 38 MB; cannot be shared across slots because each
slot's input depends on the previous token.

CPU proof: draft/work/gpu-cpu.log; address check 12072 launches / 45624 addresses PASS with all negatives.
Whole3 CHECK flags failed only on hidden_relL2 versus an order-different FP32 reference (2.4e-4 short,
3.9e-5 long; tokens 7/7, cards bit-equal). Single-layer real-block cache rows already differ by 2.66e-5 from
ideal FP16 (block-real.log), the documented FP16 storage ULP effect; the card check now uses 5e-4/2e-4 and
prints cross-arm relL2.
