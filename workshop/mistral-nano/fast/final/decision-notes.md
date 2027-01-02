## Release decisions

The original Q8 model remains the default. Choose Fast for one to four chats. Use Fast Turbo for two or Fast Turbo-Max for four only when the corresponding accuracy tradeoff is acceptable. Precision stays pinned across batch changes. Concise is a per-request choice on Fast and experimental swarm services. The default scale is zero. The same weights can answer the next request at a different scale without reloading. The adapter only affects reasoning. Switching to Heretic needs another model load.

| Item | Result | Evidence |
|---|---|---|
| Fast Q8 | Kept | 4d173047. MEASURED 640/640 full target rows, KL 0 against the frozen 16K verifier. All 45,900 replay IDs matched raw. Each required private copy recalled all three facts. |
| Fast Turbo | Opt-in | 8191a94f. MEASURED 632/640, KL 0.003078 against frozen Q8. 3/3 in all copies. The native MTP path uses separate uncompressed exchange packets. |
| Fast Turbo-Max | Opt-in | 8191a94f. MEASURED 623/640, KL 0.008914 below its 0.012 threshold. 12,240/12,240 raw replay, 3/3 per copy. Per-token 10% router mass budget and renormalization. |
| Index comparison | Limited | In the earlier matched batch check against exact indexing, the frozen policy agreed at 624/640 with KL 0.003800. Target equality above measures kernel changes using that policy. It does not imply equality with full indexing. |
| Concise on Fast | Opt-in | 459d1be0. Three zero-scale 640-row traces bit-identical, 28,542/28,542 raw replay. 3/3 per copy at scale 0.85. MEASURED 15 of 20 complete pairs. Mean hidden IDs 548.9 → 264.3, first visible 2.67 → 1.36 s, complete response 3.06 → 1.74 s. Four base turns and one active turn reached their caps. |
| Concise overhead | Missed except M1 | Active held-thought costs increased by 0.74%, 1.75%, 3.17% and 1.29% at M1/4/8/12. Zero scale adds no adapter dispatch. |
| Ten-slot Q8 and Turbo | Keep golden | d824f4f1. MEASURED staged Q8 638/640 KL 0.000800 and Turbo 634/640 KL 0.001747. Staged full logits reproduced the corresponding golden targets and recall passed. At 10×250K the three-workload harmonic rates fell from 86.29 to 86.15 Q8 and 90.30 to 89.17 Turbo. Fixed-width improvements did not carry over to whole responses. |
| Ten-slot Max | Experimental only | MEASURED 626/640 KL 0.009481, 53,846/53,846 raw replay. All three staged profiles recovered 30/30 facts with Concise off and on. Max missed the 100 visible tokens/s/chat goal at 10×250K. A separate historical prompt stopped at 146 tokens and was excluded. |
| Draft training | Rejected once | ad8dc7ff, offline trainer a5eaf06. A 31.23 s FP16 warm-start trained only the native draft readout. All 3 forced traces matched 640/640. In a single ten-slot bank the one-chat original control diverged from raw, so its +0.88% / −1.52% prose/code results are diagnostic. All 17,666 ten-chat IDs matched per arm, with −0.29% / −1.04% changes. The gain threshold was +5%. No QAT overlay is installed. |

### Stopping rules and remaining limits

The owner closed Track 1 after the paired measurements and bounded attempts. The original speed and 5% context goals were missed. The earlier Wave 1 stop followed two consecutive Neon screens below 0.4 ms. Track 4 and Track 5 each had one promotion load. Neither cleared all gates, so their candidates did not replace defaults. No further tuning is queued.

At M4 the Q8 step cost rose from 8.8352 to 9.5683 ms over the long context. The 1M score, vote and write kernels together account for about 0.77 ms at M4 and 1.80 ms at M12 in the MRI attribution. At short context, dense projections, expert work and limited draft acceptance dominate the round budget. Cached turns still have to process changed prompt suffixes and can require a host restore. These costs remain in the wall measurements.
