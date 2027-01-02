# Draft step timeline and block gaps (2026-12-25 04:2x, dspark)

All numbers MEASURED unless marked DERIVED/ESTIMATE. Sources:
- Draft loop cost (accept v3 rr_skip_mega6_v3 log + our bundle_mega6_3): enqueue
  147-196 us (avg ~170), wait 2219-2825 us, commit 466-823 us (median 631 us over
  20 arm/prompt samples); total ~3.1-3.2 ms per drafted step.
- Body wall: tp3-split-7 1.782 ms; block deltas tp3-diag-1 (sum 1750 us +32 residual).
- Ring builder: ring-probe-2 GPU durations at Q=5 and sim/forecast at Q=1,2,5.
- Head: Tp3Head 7 kernels/rank; base_approx raw measured 289.1 us (dshead filter10),
  topk/skipemit 24.3 us, quant 11.9 us; rest (cand/chain_iv/conf/norm) ~130 us.

## Whole draft call = ~3.1 ms (MEASURED sum of host enqueue + GPU wait + commit)
| part | time | floor basis | gap | notes |
|---|---:|---:|---:|---|
| enqueue host (body+head) | ~170 us | launch setup 7+? | ~130 | 0.9 us per enqueue_kernel, not modeled by sim |
| body GPU wait | 1782 us | block floors ~1000-1100 | ~700 | includes ~440 us inter-kernel gaps (62 launches/rank) |
| head GPU wait | ~460-650 us (wait - body) | base_approx issue 246 + other ~100 | ~110-300 | base_approx 289 us at 85% issue bound |
| commit (ring build) | 631 us median (466-823) | 102 us HBM weights + 3-4 launches | ~400-500 | GPU ring kernels ~260-310; remainder host/upload/sync/launch |
| TOTAL (median) | ~3.04-3.20 ms | | ~1.3-1.7 ms | goal draft 2.2 ms |

## Body 1.782 ms by block (tp3-diag-1 wall deltas; sum 1750 us)
| block | measured | floor (DERIVED) | gap | components |
|---|---:|---:|---:|---|
| routed+shared experts GU+Down | 450 us | 342 us current bytes (287 MB/card at 840 GB/s); 282 us if shared/routed weights read once | 108 (168 share) | shared W4 read 5x: 70.8 MB/card/draft duplicate; routed expert duplicates ~1.1/15 slots; GU+Down ~6 launches |
| attention + dense (mask no_attn) | 420 us | ~100-130 us (HBM 74.3 MB=88.5 us, ring L2 73.7 MB=46 us, ALU floors ~40 us; resources partly overlap) | ~290 | sim: wq_b 21.0 + wo_b 16.3 + woa_prep 3.8 + woa_w4 21.2 + quant 2.8 =65.1 us/layer x3 =195 us; attn_rp + launch gaps ~225 us; 18 launches |
| glue (open/hc_fn/hc_site x2/norm_q/kv_nr/final_pre) | 329 us | kernels sum ~176 us (hc_fn 55, hc_site 90, normq14, kvnr12, open/pre5); launch floor 22x~4.7=103; memory/compute floor ~60 | ~150-220 | launch/dependency bound; 22 launches/rank |
| FP32 matrices wq_a+wkv+router | 305 us | HBM weights (26.2+10.5+1.3)MB x3 /840 =136 us; L2 X traffic ~177 MB /1.6 TB/s=111 us | ~165 | wq_a R4 56.1 us/layer, wkv R2 29.9, router ~?; 9 launches |
| TP3 BAR0 AR + HC post x6 | 246 us | worst x8 allreduce 2x102.4 KB /6.85 GB/s=30 us/call ->180 us | ~66 | 6 calls/layer? 2 per layer x3, 41 us each |
| residual / misc | ~32 us | | | |

## Head blocks (DERIVED from wait - body; measured kernel probes)
- base_approx 289 us vs issue floor 246 us (236 instr/block-row, 107,760 wave-blocks / 103.5G): gap ~43 us (already 85-86% issue).
- topk skipemit 24.3 us, quant 11.9 us, norm/cand/chain_iv/conf ~130 us; 7 launches/rank.
- Head total gap mainly ~150-250 us of small-kernel launch/latency; no single >200 block.

## Commit 631 us median (Q mix; prose Q~2 -> 537/553, code Q~4-5 -> 806/823)
GPU kernels (sim/forecast; card ring-probe at Q=5 in parentheses):
- main_proj old fp8_gemv: sim Q1 150.4, Q2 182.6, Q5 300.6 (card Q5 334.2); floor 78.6 MB/840=93.6 us. **largest kernel ~170-300 us**.
- wkv fp8_gemv2 x3: sim Q2 16.1/layer=48.2; floor 7.86 MB/840=9.4 us; active-Q scales X traffic.
- rms_norm: sim Q2 9.65 us (card Q5 15.2); floor small, launch-bound.
- kv_nr x3: card Q5 9.9/layer=29.7 (sim stopped rc=70 unknown instruction; not used).
- ring_put x3: sim Q2 2.53/layer=7.6 (card Q5 7.5/layer).
- Sum GPU ~260-310 us at Q2 (11 launches/rank, 3 ranks); measured commit 631 -> ~320-370 us host/upload/sync/launch overhead (3 sync upload_to_vram, 33 enqueue_kernel calls, tbuf 307KB zero/copy, submit/wait).
- Floor ~102 us HBM + ~4 launches -> gap ~500 us.

## Candidate forecasts (before any card run; sim/forecast + arithmetic)
1. Transposed main_proj split-K kernels (CPU parity/gates done in work, not wired):
   - mp2 Q1=2: 108.6+reduce4.6=113.2 us vs old150.4 (-37); Q2=141.7+7.3=149.0 vs182.6 (-34).
   - mpk Q5=268.1+reduce3.9=272.0 vs old300.6 (-28); accuracy relL2 8.2e-7 vs pack rows.
   - Non-split mp refuted: sim Q5=1316 us; card commit +500-1000 us. Forecast commit -30..-40 us (<200; bundle only).
2. Commit launch fusion (wkv3 3 layers in one launch + kv_nr/ring_put3 one launch): launches/rank 11->4 (21 fewer per call across ranks), GPU kernels ~same minus ring_put ~7.6; host/upload/launch savings unmodeled by sim; estimate from measured overhead 100-230 us (needs trace). Forecast commit 631->~400-480 (-150..-230). Largest commit lever.
3. Experts shared-W4 query reuse (all5 queries read shared gate/up/down once; routed dedup by expert): 70.8 MB/card/draft unique shared bytes saved (~84 us HBM floor); shared kernel share ~100 us; kernel forecast experts 450->~350-370 (-80..-100). Combined with dsmoe CPU-ready gu_pair/down_pair (-24..-42 measured prediction) total ~-100..-140.
4. Attention dense: pair queries in attn_rp shares ring key loads (L2 73.7->36.8 MB, floor -23 us, kernel estimate -30..-60); tile wq_b/wo_b/woa near sim floors with ~30-40 us combined gap; full attention bundle forecast -60..-120.
5. Glue fusion: fuse norm_q+kv_nr (3 launches saved), fold final_pre into AR2 post, fuse wkv3; GPU kernels unchanged; launch/gap savings ~20-60 us, unmodeled by sim.
6. Head: base_approx is 85% issue bound (floor246 vs289): max ~43 us; other head launch/latency ~100; not >200.

Conclusion: commit overhead (~500 us gap) and body attention (~290 us gap) / body launch gaps (~150-220 each) are largest.
No single sim-modelled kernel change reaches 200 us alone; next build should bundle
commit launch-fusion + mp2/mpk + shared-expert query reuse (>200 us combined), with a
measured card timeline phase split (commit upload/enqueue/wait) to verify host-side gap.
