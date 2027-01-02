# Iron Rule Proof: dspark-commit-overlap

## Claim
Draft ring commit for one decode step (keep <= 5 accepted tokens) is rebuilt and handed to the
body in ~260 us less wall time (median, cards): combine the three `wkv` layers in one kernel
(`vj_dspark_fp8_gemv2_l3`) and `kv_nr`+`ring_put` into one (`vj_dspark_kv_put_l3`), stage tap/pos
uploads with `Device::enqueue_upload_ranges_to_vram` (no per-rank synchronous waits), and submit
the commit batch asynchronously so host body/head enqueue (measured 88-170 us) runs while the
commit kernels execute; the body's anchor embedding/position uploads are also staged asynchronously
on a second pinned slot. Arithmetic and rounding are unchanged: the new kernels are bit-identical
to the kernels they replace on the CPU tests, and the real-model card run is exact.

## Evidence (MEASURED, cards 0,1,2)
- Baseline `trace-commit1.log` (commit 5ab32881, prose1 depth-5, pos16/48 tokens, exact 48/48):
  17 decode commit chunks, median trace total 525.8 us; body enqueue 156 us.
- After async uploads + fused kernels (`commit-new1.log`, exact 48/48 prose1 and prose2):
  median decode commit chunk 442.9 us, enqueue 170 us.
- After deferred commit overlap + async run uploads (`commit-new2.log`, exact 48/48 prose1 and
  prose2): median decode commit trace 421.4 us, where the trace total already includes the host
  body/head enqueue during the commit GPU window; 88 us enqueue for prose1.
- Serial segment saved per decode draft step: (525.8 + 156) - 421.4 = 260.4 us median.
- New kernels vs old kernels (CPU emu, bit-identical output): `cpu_commit_fuse.log`:
  `kvput`/`kvput2` bit-exact ring; `test_gemv2_l3` bit-identical to per-layer `gemv2`.
- Mock pointer audit `body_card_audit`: `AUDIT PASS pointer_checks=38055 bad=0`; active text
  `MEASURED DSPARK_COMMIT_ASYNC active (fused wkv3/kv_put3, deferred commit overlap, async run uploads)`.
- Strict gates: vj_dspark_fp8 (gemv2_l3 24 VGPR, 1344 B LDS, 8156 B text, 0 spills) and
  vj_dspark_glue (kv_put_l3 25 VGPR, 32 B LDS, 3212 B text, 0 spills) PASS.

## Iron Rule
`ram-prove --model ds41_iq1m_tp3 --proposal p.json` with layer_overhead_us 900 -> 893.5
(6.5 us x 40 layers = 260 us per step): PROVED, baseline_us 8474.639147809054,
forecast_us 8431.30581447576 (top-level model step difference 43.33 us).

## Refuted if
A same-card draft step saves < 200 us vs baseline, or real-model draft output differs beyond the
known row-width ties, or gates fail (VGPR > 40, spills, LDS, text >= 24576 B).
