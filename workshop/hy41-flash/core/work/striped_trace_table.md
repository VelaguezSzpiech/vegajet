# Stamped trace at 200000 (longtrace1, q8s+stripecore, seed-long1200 repeated text stand-in)

MEASURED longtrace1 rc0 commit dcbe43ad (engine 3b01470d+print): 5 steps at pos 200000 (zeros=1 gen5), one load.
Loaded 68.79 GiB 26.7 s, arena 30.08/30.44 GiB, seed fill 6.3 s, q8s pack 0.041 s.
Address check 12900 launches PASS (5 steps x 3 cards x 860 launches); bounds-check time 14340 us total = 2868 us/step.
longtest1 recording median 3697 us incl bounds -> without --check-bounds about 830 us/step (+876 us table rows).
Trace sum per card0 = 57.66 ms (profiled 5 steps; longtest1 unprofiled card step ~56.98 ms); slowest card per part close (cards differ <3%).

## Per sparse layer (12 sparse attention layers; layer1 sequence has 27 launches; layer0 has dense MLP, no MoE)

MEASURED us per layer and launches; bytes are DERIVED from actual args/selected pools (extents are conservative for cache); link = DERIVED payload one direction per card.
| part | kernel | launches | us/layer (card0) | read bytes (DERIVED) | link bytes (DERIVED) | waits |
|---|---|---:|---:|---:|---:|---|
| index merge | vj_hy41_index_merge | 1 | 721.8 | 24.5 KB cells + 2 KB | 16.4 KB in | spins for 2 peers' lists; O(all^2) tie loop when scores tie (repeated seed) |
| index scan | vj_hy41_index_scan | 1 | 532.3 | ~11.3 MB (screen 2.4 + keys ~6.7 + q_b 2.2) | 16.4 KB out (2 x 8.2 KB) | 60-group internal MEET barriers |
| q_a+kv_a+gate+index_k | vj_hy41_q8s_in4 | 1 | 21.2 | 14.83 MB weights | 0 | none |
| q_b | vj_hy41_q8s_one_f8x2 | 1 | 14.4 | 8.90 MB weights | 0 | none |
| k_b | vj_hy41_q8s_kb_loop | 1 | 10.8 | 3.34 MB weights | 0 | none |
| attend (stripe core) | vj_hy41_stripe_core | 1 | 33.3 | ~0.86 MB (selected pools + qh) | 57.8 KB out | intra-card last-group fold |
| values (stripe) | vj_hy41_stripe_values | 1 | 17.5 | ~1.60 MB (v_b 1.53 + partials) | 60.5 KB in | spins for peer partial cells |
| out | vj_hy41_q8s_one_l8 | 1 | 16.4 | 9.2 MB weights | 0 | none |
| index store | vj_hy41_index_store | 1 | 20.1 | 132 KB | 0 | writes screen/keys only owner pool close |
| query norm | vj_hy41_query_norm | 1 | 4.7 | small | 0 | none |
| index w | vj_hy41_dense (F32) | 1 | 38.5 | ~196 KB | 0 | plain dense kernel launch latency |
| plain MoE rows | expert_up/down/router/top16/... | 9 (layer1) | per part: expert_up 158, expert_down 128, router 38, top16 24, routed_down 23, shared_gate/up 18/18, routed_up 17, shared_down 10, act 3 | expert_up 13.5 GB/card? (plain reads all 512 experts; sparse census 13.5GB/step all layers) | 0 | plain fallback (not fused) |
| sites | vj_hy41_hc_site site attn/ffn | 2 | 33 +33 | small | cell exchange per site | partial spins on peer cells |
| engram (L1,11,21,31 only) | engram_rows/kv/apply | 3/4 layers | kv 33.3, apply 32, rows 10 | small | 0 | none |

Totals at pos200000, all 42 layers, card0, MEASURED trace:
- Sparse 12 layers: 23.05 ms (index_merge 8.66, index_scan 6.40, plain MoE-only-of-11-layers ~4.4, sites 0.8, stripe_core 0.40, stripe_values 0.21, q8s products 0.7, index_w/store 0.71, engram 0.14, rest 0.6).
- Window 30 layers: 34.62 ms (plain attend 16.72, plain MoE 13.4, sites 1.85, q8s products 2.0, values 0.33, engram 0.4, rest 0.4).
- Whole trace 57.66 ms; 860 launches/card.

## Where the "fixed 44 ms" is (coordinator 04:44)
It is NOT one striped kernel: it is mostly the plain (unfused) kernels because the long-context arm was q8s+stripecore only (engine refused fused arms at striped context):
- Window attention plain `vj_hy41_attend`: 16.72 ms (slice gives ~27 us/layer -> ~0.9 ms, save ~15.8 ms).
- Plain MoE kernels (experts/router/top16/shared) across 41 layers: ~17.76 ms (fused ffn ~3.2 ms, save ~14.6 ms).
- Plain sites: ~2.77 ms (site4 ~1.2 ms, save ~1.6 ms).
- Striped-specific: index_merge 8.66 ms in repeated seed (O(n^2) tie loop; ESTIMATE real diverse text far smaller), index_scan 6.40 ms, stripe_core 0.40, stripe_values 0.21, link payload ~1.8 MB/card (~0.3 ms at 6.85 GB/s), index_w/store 0.7 ms.
- Host: bounds check 2.87 ms/step; recording without it ~0.83 ms; table rows 0.88 ms; token-to-token versus cards gap 4.7 ms is mostly these.

## Structural plan and forecast (DERIVED from trace + CPU study; baseline 56.98 ms longtest1 pos200000)
1. Enable the compatible fused fast arm on striped lists (`ffn+slice+site4+early+screen+engram+grids+q8s+units+iq2`; loader join/pack, SynthGuard extended for stripe kernels/pos/slice window layers). Forecast save ~32 ms -> ~25 ms (repeated seed, merge unfixed) / ~17 ms if merge tie fixed.
2. Fix index_merge tie rank to O(n log n)/counting rather than O(n^2) scan over 1536 per tied tile (exact same lower-pool tie rule). Repeated seed 8.66 ms -> ~0.5 ms; real diverse text already has few ties (ESTIMATE <1 ms baseline) so book this as exact-worst-case plus required for repeat test; CPU proof on equal-score cases.
3. Tighten screen/scan second (CPU study screen_study.txt): mean 2E/std(s)=1.34-4.15; halving bound width cuts rescored pools 78.2->40.8% at 200k and 45.2->23.3% at 1M; signed bins fix 100%-pass layers from negative-score clamping; target scan 6.4 -> ~2-3 ms (save ~3.5-4 ms).
4. Host (@lean/@ahead/@next) and launch reduction: skip per-step bounds check after first checked list for speed runs; @ahead hides rows; forecast token-to-token overhead 4.7 -> ~1 ms.
Combined target 200k: 56.98 -32 (arm) -8.2 (merge) -3.5 (scan) -3.5 (host) ~9.8 ms <-15 ms goal in repeated-seed conditions; on diverse real text estimate ~14-18 ms (merge tie saving mostly absent), still under/near 15 if screen and scan land. First implementation: (1) fused arm; then index_merge tie fix; both exact and CPU-provable.
