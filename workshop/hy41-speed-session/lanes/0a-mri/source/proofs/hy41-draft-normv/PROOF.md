# Whole draft step: vectorised norms (normv / normFv)

Current base MEASURED whole10 best6+tail3 3255.4 us short (pos=1) / 3975.5 us long (pos=2048).
Norm kernels are latency-bound: the scalar `vj_hy41_draft_norm` does 12 scalar loads per thread per
pass at n=3072 with no unrolling (runtime n) and an 8-barrier shared-memory tree per sum. MEASURED
whole10 COST: 29 norm launches = 324.3 us per step; M=7 n=3072 launches 9.6-15.5 us, M=1 n=3072
10.0-12.2 us, M=7 n=1024 4.96-5.28 us, even though each moves only 12-172 KB (floor 0.01-0.2 us).

`vj_hy41_draft_normv` and `vj_hy41_draft_normFv` (ops/kernels/vj_hy41_draft_ops.hip) keep the same
NormKA/NormFKA arguments and per-element arithmetic/FMA order but:
- load/store float4 (16 B, 4 values) per thread: 3 chunks per thread at n=3072, 1 at n=1024;
- reduce with a 64-lane wave butterfly and one __syncthreads over 4 wave sums (fixed order 0..3)
  instead of an 8-barrier shared-memory tree; normFv uses two separate 4-float shared buffers;
- host check enforces n % 4 == 0 and 16-byte alignment of every buffer (and normFv is bit-identical
  to normv followed by normv). Strict gate: normv VGPR20 SGPR26 LDS16 SCR0 TEXT1112 PASS; normFv
  VGPR27 SGPR29 LDS32 SCR0 TEXT1372 PASS.

Normv is used for 21 launches per step (2 initial, in_norm and q_a_norm and fused normF per layer =
15, final_norm 1, 3 tail embed norms); NormS stays unchanged. The reduction order differs from the
old scalar tree (deterministic; relL2 2.7e-8..8.6e-8 vs double, well inside 1e-6) so this is a
separate arm (`sw.normv`) with old kernels untouched for the baseline.

CPU proofs (draft/work/gpu-cpu.log):
- tests/test_hy41_draft_emu.cpp (work/emu_normv.log): normv with add+sum_out relL2 2.68e-8..6.46e-8
  vs double at M=7/1, n=3072/1024; normFv **bit-identical** to normv+normv and relL2 <=8.64e-8.
- hy41_fp_check.py: normFv vs normv and normv vs norm both PASS (no new rounding instruction kinds,
  same mode) (work/fpcheck_normfv.log).
- tests/test_hy41_draft_emustep.cpp (work/emustep12.log): whole 3-card step, 5 layers, 3 tail slots,
  **two consecutive steps**, 4 arms: best6+tail3 (125 launches), +s4 (125), +s4+normf (120), and
  +s4+normf+normv (120). Every aligned launch compares scratch (excluding partial/counter area),
  embeddings and caches on 3 cards: PASS all steps, no differing launch.
- tests/test_hy41_draft_addr.cpp (work/addrcheck16.log): 13 arms incl normv/normFv, both cases x
  3 cards x stamped/plain PASS, 33,024 launches / 139,212 addresses; alignment and n%4 checks
  enforced; negatives rejected.
- tests/test_hy41_draft_program.cpp (work/program13.log): scratch audit PASS (same layout).

Forecast: 21 launches x conservative 5 us saved = **105 us** off the short step (ESTIMATE; values from
the measured norm COST lines; card measurement blocked by GPUQ safety-latch HOLD at commit time, see
NOTES.md). 3255 -> 3150 us. Refuted if best6+tail3+normv is not at least 60 us faster than best6+tail3
at pos1 or pos2048, or checked tokens/conf/cards differ, or stored-row verifier fails 2e-5/5e-5.

## Addition: strided twin normSv for the lc hidden norms (vj_hy41_draft_normSv)

NormS (strided lc hidden norm, one launch per step) had its own scalar kernel; it is now switched by
the same sw.normv arm to `vj_hy41_draft_normSv`, the strided twin of normv: float4 loads of x and w,
float4 stores to out[m*out_stride + j], one wave-shuffle barrier per reduction, same arithmetic as
normv rows. Strict gate PASS VGPR16 SGPR24 LDS16 SCR0 TEXT840. CPU proof: strided relL2 5.94e-8 vs
double, **bit-identical to normv rows**, stride holes untouched (`work/emu_normsv.log`); fpcheck
normSv vs normv PASS same rounding kinds/mode (`work/fpcheck_normsv.log`); emustep15 whole 3-card
steps 2 steps 4 arms PASS (V arm uses normSv); program16 PASS; addrcheck19 17 arms 41892 launches /
178080 addresses PASS; out_stride%4 and alignment checked. Same conservative 5 us estimate for the
22nd norm launch: forecast 3145 us (110 us).
