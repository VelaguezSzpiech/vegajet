# Gaps of one Hy4.1 decode step

Trace: /srv/dev/projects/hy41-flash/synth/work/cards/step1.trace, position about 66. Floor 3.82 ms (261 tok/s), busiest card 4.26-4.37 ms.

| step | time | tok/s | assumption |
|---|---|---|---|
| plain as built | 30.4 ms | 33 | plain kernels as built (core 0e28d70d), MEASURED on three cards with synthetic weights |
| best measured kernel per part | 24.6 ms | 41 | every part that has a faster kernel on a card today takes that probe time (kernel arguments in card memory), the rest stays plain; DERIVED, the combined step is not built |
| if every kernel were good | 10.2 ms | 98 | every kernel reads at the best fitted rate (experts at DeepSeek IQ1_S rates); ESTIMATE, no such kernels exist yet |

The launches of card 0 add up to 30.62 ms against 30.35 ms measured.

us per step on card 0, largest saving first. save now = plain minus best measured (integration only). save later = best minus good.

| launch | layers | plain MEASURED | with best kernel | if good ESTIMATE | floor | save now | save later | fast kernel | owner | why the forecast missed |
|---|---|---|---|---|---|---|---|---|---|---|
| expert_up | 41 | 6431 | 6431 | 1004 | 442 | 0 | 5427 | NONE | kexp/dsexp/ffn | plain kernel: 66 GB/s on its weights (good kernels 660-840) |
| expert_down | 41 | 5224 | 5224 | 563 | 259 | 0 | 4661 | NONE | kexp/dsexp/ffn | plain kernel: 47 GB/s on its weights (good kernels 660-840) |
| attend | 42 | 1843 | 1843 | 136 | 8 | 0 | 1707 | NONE | attn | plain attention has a large fixed cost per launch; the forecast priced only the few cache bytes at this position |
| router | 41 | 1583 | 1583 | 450 | 90 | 0 | 1134 | NONE | ffn/kexp | plain kernel: 54 GB/s on its weights (good kernels 660-840) |
| routed_down | 41 | 882 | 0 | 392 | 72 | 882 | 0 | sgu_down | ffn (q8 loop) | plain kernel: 78 GB/s on its weights (good kernels 660-840) |
| gate | 42 | 1717 | 846 | 1007 | 672 | 871 | 0 | gate_s, gate_w | attn/flow (q8 loop) | plain kernel: 374 GB/s on its weights (good kernels 660-840) |
| top_16 | 41 | 958 | 958 | 122 | 0 | 0 | 836 | NONE | ffn | work without weights, not in the forecast beyond its launch |
| site_attn | 38 | 1429 | 1429 | 617 | 0 | 0 | 812 | NONE | core/flow/attn | HC mix plus the wait for the other cards; the forecast had only the exchange |
| kv_a | 42 | 737 | 0 | 239 | 28 | 737 | 0 | qa_kv | attn (q8 loop) | plain kernel: 36 GB/s on its weights (good kernels 660-840) |
| out | 42 | 1594 | 885 | 1007 | 672 | 710 | 0 | out_s, out_w | attn/flow (q8 loop) | plain kernel: 402 GB/s on its weights (good kernels 660-840) |
| shared_up | 41 | 707 | 0 | 228 | 72 | 707 | 0 | sgu_down | ffn (q8 loop) | plain kernel: 97 GB/s on its weights (good kernels 660-840) |
| site_ffn | 42 | 1290 | 1290 | 684 | 0 | 0 | 606 | NONE | core/flow/ffn | HC mix plus the wait for the other cards; the forecast had only the exchange |
| shared_gate | 41 | 734 | 535 | 228 | 72 | 200 | 307 | sgu_down | ffn (q8 loop) | plain kernel: 93 GB/s on its weights (good kernels 660-840) |
| q_a | 42 | 761 | 424 | 315 | 49 | 338 | 109 | qa_kv | attn (q8 loop) | plain kernel: 61 GB/s on its weights (good kernels 660-840) |
| shared_down | 41 | 367 | 0 | 228 | 72 | 367 | 0 | up_down | ffn (q8 loop) | plain kernel: 187 GB/s on its weights (good kernels 660-840) |
| k_b | 42 | 582 | 247 | 456 | 84 | 335 | 0 | k_b_s, k_b_w | attn (q8 loop) | as forecast |
| q_b | 42 | 728 | 411 | 552 | 224 | 317 | 0 | q_b_w | attn (q8 loop) | plain kernel: 294 GB/s on its weights (good kernels 660-840) |
| routed_up | 41 | 628 | 462 | 392 | 72 | 166 | 70 | up_down | ffn (q8 loop) | plain kernel: 109 GB/s on its weights (good kernels 660-840) |
| head | 1 | 528 | 528 | 315 | 259 | 0 | 213 | NONE | kexp | plain kernel: 468 GB/s on its weights (good kernels 660-840) |
| index_store | 12 | 240 | 240 | 36 | 0 | 0 | 205 | NONE | attn | work without weights, not in the forecast beyond its launch |
| index_k | 12 | 226 | 226 | 47 | 2 | 0 | 179 | NONE | attn | plain kernel: 7 GB/s on its weights (good kernels 660-840) |
| values | 42 | 410 | 257 | 403 | 112 | 152 | 0 | v_b_s, v_b_w | attn (q8 loop) | as forecast |
| engram | 4 | 148 | 148 | 12 | 0 | 0 | 136 | NONE | ffn | work without weights, not in the forecast beyond its launch |
| engram_kv | 4 | 241 | 241 | 140 | 35 | 0 | 101 | NONE | ffn/q8 | plain kernel: 139 GB/s on its weights (good kernels 660-840) |
| query_norm | 42 | 207 | 207 | 125 | 0 | 0 | 82 | NONE | attn | work without weights, not in the forecast beyond its launch |
| close | 4 | 109 | 109 | 65 | 0 | 0 | 44 | NONE | core | HC mix plus the wait for the other cards; the forecast had only the exchange |
| argmax | 1 | 30 | 30 | 3 | 0 | 0 | 27 | NONE | core | work without weights, not in the forecast beyond its launch |
| dense_gate | 1 | 43 | 43 | 23 | 16 | 0 | 20 | NONE | q8 | plain kernel: 348 GB/s on its weights (good kernels 660-840) |
| dense_up | 1 | 42 | 42 | 23 | 16 | 0 | 19 | NONE | q8 | plain kernel: 357 GB/s on its weights (good kernels 660-840) |
| engram_rows | 4 | 30 | 30 | 12 | 0 | 0 | 18 | NONE | ffn | work without weights, not in the forecast beyond its launch |
| site_head | 1 | 33 | 33 | 16 | 0 | 0 | 16 | NONE | core | HC mix plus the wait for the other cards; the forecast had only the exchange |
| dense_down | 1 | 36 | 36 | 23 | 16 | 0 | 13 | NONE | q8 | plain kernel: 419 GB/s on its weights (good kernels 660-840) |
| begin | 1 | 4 | 4 | 3 | 0 | 0 | 1 | NONE | core | work without weights, not in the forecast beyond its launch |
| act | 42 | 99 | 99 | 125 | 0 | 0 | 0 | NONE | ffn | work without weights, not in the forecast beyond its launch |

## Forecast against measured (Hy4.1 card results, best variant per kernel)

Mean error over 37 kernels: 15 % with the constants from before the first Hy4.1 card run, 14 % after refitting (these points are part of the refit, so the second figure is a fit error).

| lane | kernel | format | measured us | forecast | error | refit | error | GB/s |
|---|---|---|---|---|---|---|---|---|
| attn | out+gate | Q8_0 | 16.2 | 12.9 | -20 % | 13.9 | -14 % | 517 |
| kexp | ffn_in | Q8_0 | 17.2 | 12.8 | -26 % | 13.9 | -19 % | 486 |
| kexp | ffn_out | Q8_0 | 14.4 | 11.0 | -23 % | 11.9 | -18 % | 463 |
| kexp | gate_full | Q8_0 | 69.1 | 63.1 | -9 % | 69.8 | +1 % | 774 |
| kexp | gate_w | Q8_0 | 27.4 | 24.1 | -12 % | 26.3 | -4 % | 672 |
| kexp | out_s | Q8_0 | 17.8 | 14.4 | -19 % | 15.3 | -14 % | 518 |
| kexp | out_w | Q8_0 | 29.1 | 24.1 | -17 % | 26.3 | -9 % | 632 |
| kexp | qakv | Q8_0 | 13.5 | 9.4 | -30 % | 10.1 | -26 % | 386 |
| kexp | qakv_gate | Q8_0 | 34.5 | 29.9 | -13 % | 32.8 | -5 % | 684 |
| kexp | qb_w | Q8_0 | 13.9 | 11.2 | -19 % | 11.7 | -16 % | 440 |
| q8 | full_l8 | Q8_0 | 63.4 | 63.1 | -1 % | 69.8 | +10 % | 844 |
| q8 | gate_s_l8 | Q8_0 | 13.0 | 13.8 | +7 % | 15.0 | +15 % | 708 |
| q8 | gate_w_l4 | Q8_0 | 23.0 | 24.1 | +4 % | 26.3 | +14 % | 799 |
| q8 | k_b_s_f1x3 | Q8_0 | 7.4 | 12.1 | +63 % | 10.5 | +42 % | 452 |
| q8 | k_b_w_f1x3 | Q8_0 | 5.3 | 9.2 | +75 % | 8.2 | +56 % | 436 |
| q8 | kb_gate_m8 | Q8_0 | 27.8 | 30.3 | +9 % | 31.3 | +13 % | 744 |
| q8 | kb_gate_s_m16 | Q8_0 | 19.6 | 22.9 | +17 % | 22.3 | +13 % | 638 |
| q8 | out_s_l8 | Q8_0 | 13.7 | 13.8 | +1 % | 15.0 | +10 % | 672 |
| q8 | out_w_l16 | Q8_0 | 24.0 | 24.1 | +0 % | 26.3 | +10 % | 765 |
| q8 | q_a_l16 | Q8_0 | 8.2 | 7.3 | -10 % | 7.7 | -5 % | 410 |
| q8 | q_b_s_f8x2 | Q8_0 | 13.0 | 14.2 | +10 % | 15.1 | +16 % | 688 |
| q8 | q_b_w_f8x2 | Q8_0 | 9.0 | 10.8 | +20 % | 11.4 | +27 % | 683 |
| q8 | qa_kv_m16 | Q8_0 | 10.1 | 9.4 | -7 % | 10.1 | -0 % | 518 |
| q8 | qakvgate_m16 | Q8_0 | 30.2 | 29.9 | -1 % | 32.8 | +9 % | 782 |
| q8 | qb_gate_m8 | Q8_0 | 31.5 | 31.9 | +1 % | 34.5 | +10 % | 779 |
| q8 | r_down3_b1_12 | Q8_0 | 6.5 | 5.5 | -15 % | 5.7 | -12 % | 259 |
| q8 | r_down_m16 | Q8_0 | 9.2 | 9.2 | -1 % | 9.8 | +6 % | 542 |
| q8 | r_up_l8 | Q8_0 | 8.8 | 9.2 | +4 % | 9.8 | +11 % | 567 |
| q8 | sgu_down3_m8 | Q8_0 | 9.7 | 9.1 | -7 % | 9.7 | +0 % | 516 |
| q8 | sgu_down_m8 | Q8_0 | 13.0 | 12.8 | -2 % | 13.9 | +6 % | 641 |
| q8 | sh_gu_l16 | Q8_0 | 8.1 | 7.2 | -11 % | 7.7 | -5 % | 412 |
| q8 | stack_b1_12 | Q8_0 | 7.2 | 6.4 | -11 % | 6.7 | -7 % | 349 |
| q8 | stackgate_m8 | Q8_0 | 26.5 | 26.8 | +1 % | 29.4 | +11 % | 789 |
| q8 | up_down_b1_8 | Q8_0 | 11.3 | 11.0 | -2 % | 11.9 | +5 % | 594 |
| q8 | v_b_s_f4x2 | Q8_0 | 4.6 | 6.4 | +38 % | 6.1 | +33 % | 333 |
| q8 | v_b_w_f4x2 | Q8_0 | 6.7 | 9.7 | +45 % | 9.0 | +34 % | 455 |
| q8 | vb_gate_s_m8 | Q8_0 | 15.2 | 17.2 | +13 % | 17.9 | +17 % | 704 |
