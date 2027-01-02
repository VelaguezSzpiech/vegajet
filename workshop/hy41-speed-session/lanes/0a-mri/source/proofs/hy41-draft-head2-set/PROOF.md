# Whole draft step: combine sum4 + shlds2 + l8 and add coalesced head2

Whole6 MEASURED (work/cards/whole6.log, all arms tokens 7/7, cards bit-equal):
- cur 4569.3 / 5475.0 us (short pos1 / long pos2048).
- cur+sum3 4573.8 / 5447.5; cur+sum4 4564.0 / 5274.0 (sum4 best: sum 556 -> 371 us).
- cur+sum3+shlds 4243.1 / 5105.2 (shlds2 saves 330.5/342.3 us: 760 -> 431 us, 585 GB/s).
- cur+sum3+shlds+l8 3982.4 / 4843.5 (l8 saves 260.7/261.7: mm1l 609 -> 416 us; mm7l8 only small gain at unroll4).
Forecast 4500 was missed (4843.5): the rule that 8 waves doubles bandwidth on all products was refuted for mm7l8, while it held for mm1l8. Stored-row strict verifier on dumps: hidden 1.2e-6..2.75e-6 <=2e-5, conf <=1.16e-6 <=5e-5 PASS (no raised limit; free-ref difference 2.4e-4 is FP16 cache rounding shown by layer diag).

Next arm set (whole7): cur, best6 (sum4+shlds+l8), best6+head2.
head2 (ops/kernels/vj_hy41_draft_ops.hip): one 64-lane wave computes one vocab row from one full 256 B
contiguous load (64 lanes x uint32), wave shuffle dot, 16 rows per wave, 4 waves = 64 rows per block,
grid 4x = ~632 blocks = 9.9 waves/CU; Best per block, min id on ties. 17 VGPR, 32 B LDS, 0 scratch.
CPU emulator PASS on all three card vocab ranges and tie test 40321.
Forecast: 5475 -> 4460 us (sum4 201 + shlds 342 + l8 262 + head2 estimate 210 saved).
Refuted if best6+head2 is not >=200 us faster than cur at pos2048 or correctness fails.

Rounding and failure-exit checks (COMMON 04:10): split/src/tools/hy41_fp_check.py PASS for bit-identical pairs
shlds2 vs shared2, mm7l vs mm7, mm1l vs mm1 (work/fpcheck.log). Failure exit (status 1) now writes valid zeros
to sum values in ar and token 0 to picked[slot] in pick on all paths (pre-status, emu bad cell, GPU timeout);
tests/test_hy41_draft_ex_emu.cpp PASS including pick failure exit (work/gpu-cpu.log).
