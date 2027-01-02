# Whole draft step: fused post-attention norm + MLP norm (NormF)

Current base MEASURED whole10 best6+tail3 3255.4 us short (pos=1) / 3975.5 us long (pos=2048).
Per layer the draft step runs `vj_hy41_draft_norm` twice in series: `post_norm` (9.7 us measured on
card) and `mlp_norm` (14.6 us). The M=7 norm kernels move only 84 KB each (floor 0.1 us), so ~10 us per
launch is launch/cold-code/barrier cost.

`vj_hy41_draft_normF` fuses both into one launch (one 256-thread workgroup per row, grid M):
1. q1 = sum x^2 -> s1 = rsqrt(q1/n + eps); x <- x * s1 * w_post
2. u = x + residual (stored to residual); q2 = sum u^2 -> s2 = rsqrt(q2/n + eps);
   out <- u * s2 * w_mlp
Same per-row loop order and FMA order as two consecutive norm calls; explicit __syncthreads after each
sum result is read protects the shared sum buffer before its next use (the race that broke the earlier
NormF attempt). Strict gate: `vj_hy41_draft_normF` VGPR 19, SGPR 42, LDS 1024 B, 0 scratch, TEXT 1612 B,
PASS (gate/math_engine object extracted from mod). It removes 5 launches per draft step (one per layer).

CPU proofs (all in draft/work/gpu-cpu.log):
- tests/test_hy41_draft_emu.cpp: for M=7/1, n=3072/1024, `normF` is **bit-identical** to vj_hy41_draft_norm
  (post) followed by vj_hy41_draft_norm (mlp) on the same inputs, and relL2 4.0e-8..8.7e-8 vs double.
- tests/test_hy41_draft_emustep.cpp (work/emustep11.log): whole 3-card draft step (5 layers, 3 tail slots),
  **two consecutive steps**: baseline best6+tail3 vs best6+tail3+s4 vs best6+tail3+s4+normf (120 launches
  per card). Every launch's scratch (excluding partial/counter area), embeddings and caches compared:
  all equal, no differing launch PASS.
- tests/test_hy41_draft_program.cpp (work/program12.log): dependency/scratch audit PASS including normF
  programs (scratch 3.76 MB < 4 MB).
- tests/test_hy41_draft_addr.cpp (work/addrcheck15.log): 11 arms incl normf, both cases x 3 cards x
  stamped/plain PASS, 28,590 launches / 119,778 addresses, negatives rejected (normF x/residual/out/w_post/
  w_mlp checked).
- hy41_fp_check.py: normF uses only rounding instruction kinds present in norm, same mode, PASS
  (work/fpcheck_normf.log).
- Stored-row verifier limits stay hidden 2e-5 / conf 5e-5 (whole10/11 logs).

Forecast: 5 launches saved, each measured norm launch overhead ~9.6-15.5 us; conservative 8 us per layer
(only the fixed launch/code overhead) = **40 us** off the short step: 3255 -> 3215 us (ESTIMATE; whole
card measurement blocked by the GPUQ safety-latch HOLD at commit time, see NOTES.md). Refuted if
best6+tail3+normf is not faster by at least 20 us at pos1 or pos2048, or any checked tokens/conf/cards
differ, or stored-row verifier fails limits 2e-5/5e-5.
