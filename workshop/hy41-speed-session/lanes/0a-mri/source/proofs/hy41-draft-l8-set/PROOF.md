# Whole draft step: sum3/sum4 attention sum and LDS-staged output matrix shlds2

Baseline whole4 MEASURED: cur (oldscore+mm7l+mm1l+sum2+shared2) 4586 us short, 5466 us long.
Long card0 breakdown: mm7l 1497, shared2 780, mm1l 608, sum2 555, ar 505, norm 417, score 355, head 287,
softmax 58, pick 168, value 85, q 71, conf 55, silu 26, append 20, embed 16, copy2, fuse2.

## Change 1: sum3/sum4 (ops/kernels/vj_hy41_draft_split.hip)
sum2 uses 16 stripes x 32 dims, 16 WGs per head = 176 WGs for 11 heads (2.75 WGs/CU = 11 waves/CU) and each
thread loops over 64 pools. sum3 uses J=8 (64 stripes, 32 est groups, 16 pools/thread, 704 WGs = 44 waves/CU),
sum4 uses J=16 (32 stripes, 16 est groups, 32 pools/thread, 352 WGs). Same per-thread FMA order and fixed LDS
reduction, only the reduction order changes; CPU emulator relL2 <= 2.59e-7 vs double (work/emu_new4.log).
sum3 27 VGPR, 24 SGPR, 7168 B LDS, 0 scratch; sum4 same (strict gate PASS).

## Change 2: shlds2 (ops/kernels/vj_hy41_draft_shared.hip)
shared2 runs 1264 WGs for the vocabulary output matrix; each WG has 16 subwarps of 16 lanes, R=2 rows each,
and every subwarp loads the whole 86 KB x (7x3072 F32) from global for its row pair: 1.37 MB of x loads per
WG, 16x the 247.7 MB weights, 317.5 GB/s measured. shlds2 keeps the same 32-row WG, subwarps and per-lane/FMA
order, but walks 128-column chunks and stages x[7][128] once per chunk in LDS (float4 layout, 3584 B); weights
stay row-major 16-byte loads. 16-lane shuffle reduction unchanged; CPU test confirms shlds2 is bit-identical to
shared2 on synthetic weights with guard pages (work/shared6.log). 39 VGPR, 24 SGPR, 3584 B LDS, 0 scratch.

## Forecast
Long 5466 -> 4900 us (ESTIMATE: sum 555 -> 255, shared 780 -> 514). Refuted if best new arm is not >=200 us
faster than cur at pos2048, any tokens differ, cards disagree, or stored-row verification fails unchanged
limits 2e-5 hidden / 5e-5 conf.

## Correctness procedure (restores the 2e-5 limit after coordinator 02:24)
Direct hidden_relL2 vs the free-own FP32 reference is 2.4e-4 short / 4.2e-5 long because own FP16 cache rows are
rounded at different ULP boundaries. CPU layer-by-layer diag (work/diag_short2.log): f32-vs-f64 free 2.8e-4,
layer flips grow 19 -> 1339 of 4032 entries; with the SAME stored rows fed to double, short hidden relL2 is
5.34e-6. The card job dumps the actually stored own rows and hidden/conf; tools/hy41_draft_verify.py computes
the double reference from those stored rows and enforces hidden<=2e-5 and conf<=5e-5 (self-test PASS
work/verify_selftest.log). Cards also checked bit-equal and cross-arm tokens equal in the job.
