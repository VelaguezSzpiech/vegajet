# Whole draft step: head sharing in draft attention score and value sum (long context)

Measured long-context COST (whole10 best6+tail3, case1 pos=2048, card0): long step 3975.5 us, of which
`vj_hy41_draft_score` 356.2 us and `vj_hy41_draft_sum4` 369.4 us (5 layers; at short np=2 they are 39.8
and 22.2 us). Each card has 11/11/10 heads. Old kernels launch one group per head: score reloads the
same cache keys for every head (26.2 MB/layer/card = 131 MB per step); sum4 reloads the same 512-wide
cache value stripe for every head (23.2 MB/layer/card = 116 MB per step).

New kernels (`ops/kernels/vj_hy41_draft_split.hip`), selected by `sw.hshare` only when
`n_pools >= kDraftAttnHPools (=128)` so short contexts keep the original kernels and grids:
- `vj_hy41_draft_scoreH`: one group loads its 4 pools' keys once and evaluates `kDraftAttnHScore=4`
  heads over them (ceil(nh/4) head batches: 3/3/3 groups instead of 11/11/10; key traffic 131 -> 36 MB
  DERIVED). Same per-head FMA order, shuffle order and score store as `score` -> bit-identical.
- `vj_hy41_draft_sum4H`: one group reads each cache value once and accumulates `kDraftAttnHSum=3` heads
  over the same `sum_multi<16>` accumulation order, reducing one head at a time through the same 7 KB
  LDS buffer (ceil(nh/3) head batches: 4/4/4 groups; value traffic 116 -> 42 MB DERIVED; score reads
  unchanged). Bit-identical to `sum4`.

Strict gate PASS: `scoreH` VGPR 61 SGPR 21 LDS 0 SCR 0 TEXT 1852 (5-wave >40, same class as score
62); `sum4H` VGPR 64 SGPR 40 LDS 7168 SCR 0 TEXT 2488 (5-wave >40). `hy41_fp_check` scoreH vs score
and sum4H vs sum4: PASS, same rounding instruction kinds and same floating-point mode
(`work/fpcheck_hshare.log`).

CPU proofs (`draft/work/gpu-cpu.log`):
- `tests/test_hy41_draft_emu.cpp` (`work/emu_hshare.log`): `scoreH` **bit-identical** to `score` and
  `sum4H` **bit-identical** to `sum4` for nh=1,2,9,10 and np=3,6,40,64,515 (all full and partial
  head batches); attention output also still matches the double reference to relL2 <=1e-6.
- `tests/test_hy41_draft_emustep.cpp` (`work/emustep14.log`): two consecutive whole 3-card steps,
  4 arms, scratch/embeddings/caches equal after every aligned launch PASS.
- `tests/test_hy41_draft_program.cpp` (`work/program15.log`): PASS.
- `tests/test_hy41_draft_addr.cpp` (`work/addrcheck18.log`): 17 arms incl hshare, both cases x 3
  cards x stamped/plain PASS, **41,892 launches / 178,080 addresses**; scoreH/sum4H grid/shape
  checks enforced; negatives rejected.
- Stored-row verifier limits stay hidden 2e-5 / conf 5e-5 (whole10/11 PASS).

Forecast: head sharing cuts ~169 MB of long-context attention reads at pos2048 (DERIVED); ESTIMATE
150 us off the long step (score ~-70, sum4 ~-80; conservative because instruction/latency terms do
not shrink). 3975.5 -> 3825.5 us; short context is unchanged (old kernels selected for np<128).
Refuted if best6+tail3+hshare is not at least 80 us faster than best6+tail3 at pos2048 (long context)
in the same load, or any checked tokens/conf/cards differ, or stored-row verifier fails 2e-5/5e-5.
