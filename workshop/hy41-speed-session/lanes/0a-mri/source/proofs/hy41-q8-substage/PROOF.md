# hy41-q8-substage

Stage A (`q_a + kv_a (+ index_k)`) after `+beside` is a small launch: 25 window / 27 sparse tiles of
64 rows on 60 CUs. `vj_hy41_q8s_in_sub8` splits every 64-row tile into two 32-row workgroups
(grid 50 / 54, block 512, 8 waves, 42 VGPR, 0 spills) and keeps the exact record arithmetic and
8-part sum order of `vj_hy41_q8s_in8`. Lanes 0..31 of each wave compute; lanes 32..63 only take
the barrier. Weights stay in the unchanged q8s layout.

- CPU check `q8/work/cpu_sub.log`: guarded mmap buffers on real `VERIFIED-PART1` layers 30 (window)
  and 1 (sparse), injected real FP16 subnormal scales: bit-exact `memcmp==0` against
  `vj_hy41_q8s_in8` for nseg 2/3/4, relL2 <= 1e-6 vs double; `hy41_fp_check.py` PASS (same
  rounding instruction kinds and mode as in8).
- Forecast `q8/work/sub_sim_final.log`: in4 12.33 / 12.39 us -> in_sub8 9.03 / 9.48 us; applied to
  the measured beside.tsv sum 456.16 us = -133.9 us/step (window 3.30, sparse 2.91 us/layer).
- Card check: alternating in4 vs in_sub8 on one card, kBatch=64 over >48 MiB weight rings, all
  VRAM spans verified before the first launch, modules loaded before activation, outputs checked
  against double <= 1e-6.
- Refuted if the paired median saves under 80 us/step or any output exceeds relL2 1e-6.
