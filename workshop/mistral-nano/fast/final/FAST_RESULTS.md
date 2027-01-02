# Mistral 5 Nano results on three MI50s

## Visible output and time to answer

MEASURED. Rates are per chat, in prose / code / edit order. Greedy original weights, 256 visible tokens, first excluded. Each timing includes host work and excludes cooling before the turn. All Fast readers used a shared document with private prompts. The ten-slot service used its own shared document. 8K means 8,192 in Fast and 8,160 in the ten-slot comparison. 250K means 249,984 and 1M means 1,047,552. Each chat needs space for its answer.

The last columns are a separate test of coding and editing requests using the model’s native reasoning markers. Seconds to the first visible token and to the end of the answer are means over matched pairs reaching EOS in both arms. Lower is better. The columns compare scale 0 → scale 0.85 on one resident service. Counts use only the completed pairs. Golden services have no adapter.

| Chat count | Prefix | Profile | Median visible tok/s | Slowest visible tok/s | First visible s | Complete s | Pairs |
|---:|---|---|---|---|---:|---:|---:|
| 1 | 8K | Fast Q8 | 187.4 / 237.2 / 281.7 | 187.2 / 236.9 / 281.5 | 1.63 → 0.98 | 1.87 → 1.33 | 2 |
| 1 | 250K | Fast Q8 | 182.9 / 225.8 / 287.5 | 182.9 / 225.8 / 287.5 | 4.31 → 2.54 | 4.67 → 2.84 | 2 |
| 1 | 1M | Fast Q8 | 180.4 / 217.6 / 283.4 | 179.9 / 216.3 / 283.3 | 0.07 → 0.07 | 0.51 → 0.50 | 1 |
| 2 | 8K | Fast Turbo | 170.4 / 204.4 / 234.8 | 162.0 / 197.0 / 231.0 | 2.42 → 0.82 | 2.76 → 1.16 | 2 |
| 2 | 250K | Fast Turbo | 147.8 / 197.2 / 227.0 | 145.6 / 189.1 / 219.3 | 4.88 → 2.76 | 5.33 → 3.03 | 2 |
| 2 | 1M | Fast Turbo | 149.4 / 188.5 / 214.0 | 148.6 / 177.7 / 206.7 | 0.07 → 0.07 | 0.77 → 0.76 | 1 |
| 4 | 8K | Fast Max | 132.3 / 159.1 / 172.3 | 130.8 / 153.5 / 167.9 | 2.32 → 1.37 | 2.68 → 1.73 | 3 |
| 4 | 250K | Fast Max | 124.6 / 144.2 / 167.4 | 121.5 / 139.2 / 147.7 | 3.22 → 1.00 | 3.69 → 1.49 | 2 |
| 8 | 8K | Golden Q8 | 91.5 / 101.0 / 110.9 | 88.5 / 98.9 / 107.7 | — | — | — |
| 8 | 8K | Staged Q8 | 91.4 / 100.7 / 109.7 | 88.4 / 99.1 / 100.1 | 4.36 → 2.59 | 5.25 → 3.40 | 4 |
| 8 | 8K | Staged Turbo | 93.7 / 105.7 / 116.6 | 91.2 / 101.9 / 102.6 | 4.06 → 2.81 | 4.88 → 3.63 | 3 |
| 8 | 8K | Staged Max | 96.9 / 109.0 / 115.8 | 94.4 / 107.8 / 110.8 | 4.91 → 2.96 | 5.56 → 3.84 | 3 |
| 8 | 250K | Golden Q8 | 86.5 / 100.4 / 110.8 | 85.0 / 93.5 / 108.6 | — | — | — |
| 8 | 250K | Golden Turbo | 92.5 / 102.6 / 114.2 | 87.7 / 99.2 / 108.9 | — | — | — |
| 8 | 250K | Staged Q8 | 85.6 / 97.8 / 107.3 | 84.5 / 94.0 / 104.5 | No pair | No pair | 0 |
| 8 | 250K | Staged Turbo | 91.6 / 102.3 / 108.6 | 87.1 / 99.3 / 105.1 | No pair | No pair | 0 |
| 8 | 250K | Staged Max | 93.9 / 104.7 / 113.0 | 91.0 / 101.7 / 109.7 | 5.06 → 3.20 | 5.81 → 4.12 | 3 |
| 10 | 8K | Golden Q8 | 82.5 / 87.8 / 94.6 | 81.6 / 86.0 / 92.9 | — | — | — |
| 10 | 8K | Staged Q8 | 82.5 / 88.1 / 95.3 | 81.4 / 85.2 / 92.5 | 5.24 → 3.01 | 6.23 → 3.88 | 4 |
| 10 | 8K | Staged Turbo | 85.3 / 90.6 / 101.3 | 84.2 / 88.7 / 93.0 | 5.44 → 2.83 | 6.30 → 3.77 | 4 |
| 10 | 8K | Staged Max | 87.9 / 94.8 / 104.7 | 86.8 / 91.3 / 101.8 | 6.06 → 3.46 | 6.92 → 4.49 | 3 |
| 10 | 250K | Golden Q8 | 79.7 / 85.1 / 95.6 | 78.9 / 82.9 / 94.6 | — | — | — |
| 10 | 250K | Golden Turbo | 83.6 / 88.4 / 100.6 | 80.4 / 87.3 / 99.4 | — | — | — |
| 10 | 250K | Staged Q8 | 78.8 / 84.9 / 96.6 | 78.0 / 82.4 / 94.9 | No pair | No pair | 0 |
| 10 | 250K | Staged Turbo | 82.8 / 88.0 / 98.0 | 81.1 / 86.5 / 96.6 | 7.35 → 5.82 | 8.04 → 6.59 | 1 |
| 10 | 250K | Staged Max | 84.2 / 90.2 / 97.0 | 82.6 / 88.5 / 96.5 | 6.11 → 3.63 | 7.00 → 4.74 | 4 |

At 1M, both Fast comparisons are code-only with no hidden thought on either side. Both base edit requests ran out of budget with no visible answer. Concise finished them in 1.678 and 2.495 seconds. There were 15 completed Fast pairs out of 20. The staged ten-slot test capped at 732 tokens. At 250K the staged Q8 baseline had no complete answer in 8 or 10 slots. Concise completed 5/8 and 6/10 respectively. The 250K Max times are for only 3/8 and 4/10 pairs. See the linked logs for all caps.

The 1M endpoint is unsupported at C4, C8 or C10. Golden Turbo at 8K was outside the measured ten-slot set. Fast 250K C1 and C2 come from the Track 3 direct controls. All other Fast rates come from Tracks 1–2.

## Additional Fast measurements

| Chat count | Prefix | Profile | Median visible tok/s | Slowest visible tok/s | First visible s | Complete s | Pairs |
|---:|---|---|---|---|---:|---:|---:|
| 1 | 8K | Fast Max | 182.2 / 252.8 / 278.2 | 182.0 / 252.8 / 278.2 | — | — | — |
| 1 | 8K | Fast Turbo | 178.5 / 238.0 / 275.9 | 178.4 / 237.8 / 275.6 | — | — | — |
| 1 | 1M | Fast Max | 163.8 / 241.8 / 290.1 | 163.1 / 241.2 / 289.5 | — | — | — |
| 1 | 1M | Fast Turbo | 176.7 / 211.2 / 275.1 | 176.1 / 210.7 / 275.0 | — | — | — |
| 2 | 8K | Fast Max | 160.9 / 201.3 / 234.8 | 160.1 / 195.4 / 232.1 | — | — | — |
| 2 | 8K | Fast Q8 | 162.4 / 198.9 / 226.7 | 160.6 / 194.7 / 220.3 | — | — | — |
| 2 | 1M | Fast Max | 144.3 / 198.1 / 223.7 | 141.1 / 196.6 / 218.3 | — | — | — |
| 2 | 1M | Fast Q8 | 149.8 / 180.1 / 214.3 | 145.7 / 174.2 / 213.2 | — | — | — |
| 4 | 8K | Fast Q8 | 128.4 / 149.8 / 165.1 | 124.3 / 147.0 / 151.9 | — | — | — |
| 4 | 8K | Fast Turbo | 133.3 / 156.2 / 177.1 | 131.1 / 145.2 / 159.9 | — | — | — |
| 4 | 250K | Fast Q8 | 117.1 / 140.3 / 151.5 | 111.3 / 134.6 / 131.3 | — | — | — |
| 4 | 250K | Fast Turbo | 117.7 / 142.8 / 157.4 | 115.4 / 133.6 / 137.3 | — | — | — |

## Fixed continuation and context growth

MEASURED in ms per step. Growth is DERIVED from the unrounded step times. For example, Turbo M12 uses 12.818140 and 14.555607 ms, giving 13.55475%. The limit was 5%.

| Target | M | 8K | 250K | 1M | 8K to 1M |
|---|---:|---:|---:|---:|---:|
| Fast Q8 | 1 | 6.6490 | 7.0925 | 7.3305 | 10.25% |
| Fast Q8 | 4 | 8.8352 | 9.4178 | 9.5683 | 8.30% |
| Fast Q8 | 8 | 10.7616 | 11.6047 | 11.9180 | 10.75% |
| Fast Q8 | 12 | 13.1448 | 14.3463 | 14.9557 | 13.78% |
| Fast Turbo | 1 | 6.8766 | 7.2996 | 7.4161 | 7.85% |
| Fast Turbo | 4 | 8.8739 | 9.4781 | 9.6341 | 8.57% |
| Fast Turbo | 8 | 10.5121 | 11.3627 | 11.6512 | 10.84% |
| Fast Turbo | 12 | 12.8181 | 14.0280 | 14.5556 | 13.55% |
| Fast Max | 1 | 6.8960 | 7.3121 | 7.4318 | 7.77% |
| Fast Max | 4 | 8.7904 | 9.3604 | 9.5290 | 8.40% |
| Fast Max | 8 | 10.2061 | 11.0825 | 11.3814 | 11.52% |
| Fast Max | 12 | 12.3554 | 13.5695 | 14.1705 | 14.69% |

## Why the speed targets were missed

DERIVED. A higher number of accepted tokens per round, a faster verifier, or both are necessary. The required rates use the original minimum goal times the measured total round cost. Per-round medians can differ slightly from a ratio of overall medians.

| Chats | Longest tested | Work | Median / slowest | Target | Tokens/round | Needed | Verify / draft / host ms |
|---:|---|---|---|---:|---:|---:|---|
| 1 | 1M | prose | 180.4 / 179.9 | 220 | 1.635 | 1.993 | 8.403 / 0.556 / 0.101 |
| 1 | 1M | code | 217.6 / 216.3 | 300 | 2.099 | 2.893 | 8.804 / 0.694 / 0.147 |
| 1 | 1M | edit | 283.4 / 283.3 | 400 | 2.931 | 4.136 | 9.490 / 0.681 / 0.170 |
| 2 | 1M | prose | 149.4 / 148.6 | 190 | 1.645 | 2.092 | 10.079 / 0.764 / 0.170 |
| 2 | 1M | code | 188.5 / 177.7 | 240 | 2.209 | 2.810 | 10.556 / 0.957 / 0.195 |
| 2 | 1M | edit | 214.0 / 206.7 | 300 | 2.621 | 3.673 | 11.134 / 0.867 / 0.241 |
| 4 | 250K | prose | 124.6 / 121.5 | 160 | 1.541 | 1.978 | 11.437 / 0.845 / 0.083 |
| 4 | 250K | code | 144.2 / 139.2 | 200 | 2.008 | 2.785 | 12.585 / 1.244 / 0.094 |
| 4 | 250K | edit | 167.4 / 147.7 | 240 | 2.489 | 3.567 | 13.654 / 1.105 / 0.104 |

The two-chat slowest-to-median limit of 3% missed on code and edits at 1M. Both fixed-width and speculative wall rates count private timing. No settings from the failed QAT trial are used here.

Evidence in the Fast build folder includes path-b/MEASURED.md, path-c/MEASURED.md, path-a/TTA.md, path-a/timing.json, swarm4/Scoreboard.md, spec5/Scoreboard.md and spec5/control-check.md.

## Answer completion and visible throughput with reasoning

MEASURED. Fast uses only matched completed pairs for the mean number of thought tokens and visible tokens per second. Its code and edit tasks have a 1,536-token limit at 8K and 250K and 820 at 1M. The experimental ten-slot table uses every submitted answer through the cap or completion for those two statistics. Its limit is 732 tokens. The complete-pair timing comparison above uses only prompts that finished on both sides in both tests.

| Service | Prefix | C | Completed off → on | Submitted per setting | Pairs | Mean hidden tokens off → on | Visible tok/s off → on |
|---|---|---:|---|---:|---:|---:|---:|
| Fast Q8 | 8K | 1 | 2 → 2 | 2 | 2 | 386.5 → 220.5 | 64.7 → 95.1 |
| Fast Turbo | 8K | 2 | 2 → 2 | 2 | 2 | 538.0 → 135.0 | 44.4 → 98.4 |
| Fast Max | 8K | 4 | 3 → 4 | 4 | 3 | 355.0 → 175.7 | 45.0 → 64.2 |
| Fast Q8 | 250K | 1 | 2 → 2 | 2 | 2 | 1120.5 → 666.5 | 31.5 → 56.1 |
| Fast Turbo | 250K | 2 | 2 → 2 | 2 | 2 | 1018.5 → 595.5 | 25.5 → 43.5 |
| Fast Max | 250K | 4 | 3 → 3 | 4 | 2 | 520.5 → 101.5 | 62.0 → 78.7 |
| Fast Q8 | 1M | 1 | 1 → 2 | 2 | 1 | 0.0 → 0.0 | 280.4 → 281.9 |
| Fast Turbo | 1M | 2 | 1 → 2 | 2 | 1 | 0.0 → 0.0 | 183.7 → 186.3 |
| Staged Q8 | 250K | 8 | 0 → 5 | 8 | 0 | 731.0 → 483.6 | 0.0 → 16.0 |
| Staged Q8 | 250K | 10 | 0 → 6 | 10 | 0 | 731.0 → 492.8 | 0.0 → 12.9 |
| Staged Q8 | 8K | 8 | 4 → 7 | 8 | 4 | 558.5 → 372.6 | 12.4 → 28.6 |
| Staged Q8 | 8K | 10 | 4 → 9 | 10 | 4 | 593.0 → 319.8 | 8.4 → 28.0 |
| Staged Turbo | 250K | 8 | 0 → 4 | 8 | 0 | 714.6 → 471.9 | 2.3 → 19.9 |
| Staged Turbo | 250K | 10 | 1 → 5 | 10 | 1 | 701.7 → 495.4 | 3.2 → 15.4 |
| Staged Turbo | 8K | 8 | 3 → 7 | 8 | 3 | 603.2 → 337.2 | 10.2 → 29.2 |
| Staged Turbo | 8K | 10 | 4 → 9 | 10 | 4 | 605.5 → 310.9 | 8.3 → 27.6 |
| Staged Max | 250K | 8 | 3 → 6 | 8 | 3 | 631.6 → 425.9 | 8.8 → 24.4 |
| Staged Max | 250K | 10 | 4 → 8 | 10 | 4 | 629.2 → 414.9 | 7.8 → 21.5 |
| Staged Max | 8K | 8 | 3 → 7 | 8 | 3 | 644.4 → 320.8 | 9.2 → 32.3 |
| Staged Max | 8K | 10 | 3 → 9 | 10 | 3 | 657.1 → 340.2 | 6.4 → 27.3 |

## Original goals and later promotion gates

MEASURED unless labeled DERIVED. Speeds are per chat in prose / code / edit order. A miss remains a miss after a phase closes.

| Goal | Result | Measurement and remaining limit |
|---|---|---|
| One chat at 1M, 220 / 300 / 400 minimum | Missed | Fast Q8 180.4 / 217.6 / 283.4. The verifier takes 8.40–9.49 ms per round. Prose needs 1.99 tokens per round at that cost and delivered 1.64. |
| Two chats at 1M, 190 / 240 / 300 minimum | Missed | Fast Turbo 149.4 / 188.5 / 214.0. Code needs 2.81 tokens per round and delivered 2.21. |
| Two-chat slowest within 3% | Mixed | DERIVED 0.5%, 5.7% and 3.4% below the median at 1M. Different accepted draft lengths affect the tail. |
| Four chats at 250K, 160 / 200 / 240 minimum | Missed | Fast Max 124.6 / 144.2 / 167.4. Edits need 3.57 tokens per round and delivered 2.49. |
| Context cost at most 5% | Missed | DERIVED +8.30% to +13.78% for Q8 over the four measured widths from 8K to 1M. The grouped scorer reduced the scan cost but selection and long-prefix reads still grow. |
| Track 1 Q8 M1 / M4 / M8 at most 5.95 / 8.0 / 9.8 ms | Missed | 6.649 / 8.835 / 10.762 ms at 8K. Dense work and expert verification still dominate. |
| 1×1M, 2×1M, 4×250K and one growth to 512K | Passed | Installed Q8 21/21 required facts plus 3/3 after 524,160 prompt tokens with 128 reserved. One shared document, private requests. |
| 180 ms cached read at 250K | Mixed | Installed Q8 Pi turn medians 990.0 and 105.2 ms. Slowest 2,301.7 and 385.2 ms. The latter turn already had a resident prefix. A host restore or longer changed suffix costs more. |
| Fast target quality and answer replay | Passed against frozen target | Q8 640/640 KL 0, Turbo 632/640 KL 0.003078. Max 623/640 KL 0.008914 under the separate 0.012 gate. All private fact copies passed. Exact indexing differs from the frozen index. |
| Fast Concise | Opt-in | Scale zero byte-identical. DERIVED 43.1% lower completion time for 15 complete pairs, 5 unmatched caps. Active overhead missed 1% at M4, M8 and M12. |
| Ten-slot replacements | Withheld | Q8 and Turbo passed quality but lost aggregate throughput. Max 90.18 tok/s/chat at ten, below 100. At 250K several capped baseline requests prevent a paired Concise comparison. |
| MTP training | Dropped | One trained head, one A/B/A load. Best ten-chat change was −0.29% on prose. The one-chat control on the ten-slot engine also failed raw replay. The 5% gate failed. |
| Isolation, hardware and safety | Limits respected | 175 W, 1,140 MHz, at most 28.444 GiB/card in the five tracks. No UE/DE. No observed timed decode pauses. The installed Q8 growth read needed cooling and a later stale monitor heartbeat stopped that server. The transient recovery is recorded separately. |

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

## Installed checks

MEASURED on the local loopback services after the shared client upgrade. Each Pi turn generated exactly 256 tokens using a test budget hook. Pi reported the length cap on stderr. A fully hidden answer contributes zero visible output. Prefill is the server’s read time for the uncached suffix and any state restore. Pi wall time includes local startup. The Q8 system header came directly from Pi. On Turbo and Max the test hook changed only the displayed model name in the system header to match the recorded Q8 prefix. The real provider, requested profile, model ID, questions and session history stayed in place. Separate short client checks use normal headers.

| Service | Chats | Prefix | Turn | Cached minimum | Visible / generated | Read median / slowest ms | Wall s |
|---|---:|---|---:|---:|---:|---:|---:|
| fast | 1 | 1M | 1 | 1,047,552 | 256 / 256 | 75.5 / 75.5 | 2.86 |
| fast | 1 | 1M | 2 | 1,047,584 | 256 / 256 | 417.8 / 417.8 | 2.70 |
| fast | 2 | 1M | 1 | 1,047,552 | 512 / 512 | 77.8 / 79.2 | 2.79 |
| fast | 2 | 1M | 2 | 1,047,584 | 256 / 512 | 419.6 / 421.2 | 3.39 |
| fast | 4 | 250K | 1 | 249,984 | 256 / 1,024 | 990.0 / 2301.7 | 8.06 |
| fast | 4 | 250K | 2 | 250,016 | 0 / 1,024 | 105.2 / 385.2 | 3.40 |
| fast-turbo-concise | 2 | 1M | 1 | 1,047,552 | 512 / 512 | 77.3 / 79.6 | 2.89 |
| fast-turbo-concise | 2 | 1M | 2 | 1,047,584 | 256 / 512 | 423.4 / 424.8 | 3.40 |
| fast-turbo-max-concise | 4 | 250K | 1 | 249,984 | 256 / 1,024 | 69.7 / 70.6 | 3.01 |
| fast-turbo-max-concise | 4 | 250K | 2 | 250,016 | 0 / 1,024 | 105.0 / 385.0 | 3.28 |

All three facts were recovered in each tested copy. The two 1M copies and four 250K copies use private questions on a shared document.
- The 180 ms read goal for fast at 250K on turn 1 was missed at 990.0 ms median and 2301.7 ms slowest.
- The 180 ms read goal for fast at 250K on turn 2 was met at 105.2 ms median and 385.2 ms slowest.
- The 180 ms read goal for fast-turbo-max-concise at 250K on turn 1 was met at 69.7 ms median and 70.6 ms slowest.
- The 180 ms read goal for fast-turbo-max-concise at 250K on turn 2 was met at 105.0 ms median and 385.0 ms slowest.

Growth from 249,984 cached tokens to 524,160, with 128 reserved, recalled 3/3 in 547.82 seconds including prefill. The engine request took 546.36 seconds including 300.24 seconds of active prefill. There were 5 long complete 8,192-token intervals during the read. The final partial interval through the answer took 54.3 seconds. DERIVED extra time of about 246.1 seconds beyond active prefill and decode includes cooling and host overhead. The shutdown log reports 246.011 seconds of cooling over the entire lease. Only the growth interval reached the sampled thresholds. This long growth read is separate from the timed Pi decode cohorts.

### Hardware per lease

MEASURED peaks across cards, taking the maximum of the guard log and the independent timeseries. Each grant included 175 W and 1,140 MHz. No timed decode pause was observed. Long growth prefill cooling is included in the figures above.

| Service | GiB/card | Junction °C | HBM °C | VrMem1 | Requests | UE / DE | Release ms |
|---|---:|---:|---:|---:|---:|---|---:|
| golden-q8 | 28.351 | 73 | 64 | 118 | 132 | 0 / 0 | 124 |
| fast | 26.514 | 83 | 71 | 122 | 42 | 0 / 0 | 122 |
| fast-turbo header check, stopped | 26.566 | 73 | 61 | 115 | 2 | 0 / 0 | 129 |
| fast-turbo | 26.566 | 64 | 56 | 112 | 51 | 0 / 0 | 117 |
| fast-turbo-max | 26.566 | 64 | 56 | 111 | 34 | 0 / 0 | 120 |
| swarm-turbo-max | 28.414 | 62 | 52 | 110 | 35 | 0 / 0 | 127 |

### Transient stop during the installed client tests

After the Q8 Pi turns, recall, HTTP toggle and direct delegate checks, the monitor stopped the service on a stale telemetry reading. The next Pi SDK request found no listener. GPUQ recorded a stale or invalid heartbeat and reported all cards clear. The queue's audited helper classified it as transient, passed preflight and cleared the latch once. The audit ID is `HOLD.cleared-1798516230`. No thermal trip or memory error was reported. The Q8 engine released three queues in 122 ms with zero release errors. The last VrMem1 sample was 114. The separate log of the failed tool call is retained.

The Q8 engine reported 246.011 seconds of cooling over the lease. The growth request accounts for that total to within 53 ms after subtracting active prefill and decode. All eight sampled threshold readings fell during that request. The 14 long-context Q8 Pi turns reached a sampled peak of 117 on VrMem1 and 59 °C on HBM. The 256-token cap applied to hidden plus visible tokens. Eight Q8 turns produced only hidden tokens under that cap. The normal client budget is 16,384. No capped thought counts as visible throughput.

The evidence is in `final/logs/fast.log`, `final/proof/fast-health.json`, `final/proof/fast-tool.log`, and the four `final/proof/stop-*` records. The engine sample timestamps and raw guard peaks are retained separately.

### Why the test hook fixes one header

The original recorded header identifies the model as “Nano fast”. The first Turbo service recovered all six facts by HTTP, then Pi’s “Nano fast-turbo” label changed the first block of the system prompt. One request began an uncached read. The lease budget refused the second. I stopped that load after the refusal. No Pi result from this attempt appears in the cache or speed tables. The server drained with zero errors in 129 ms. The record is in `final/logs/turbo-header` and `final/proof/turbo-header`.

For the two additional Concise cache checks, the test hook validates the exact system prompt, fixes just the displayed title, pins the 256-token limit and aligns client start times. The profile, weight and adapter selections still go through the installed server. Ordinary users get a cache hit only for an identical token prefix. A different Pi profile, directory, message or system prompt can require a fresh read. The benchmark preloads contain the controlled document only.

## How to use the results

Use `nano-fast` for Q8, `nano-fast-turbo` for INT8 exchange and `nano-fast-turbo-max` for INT8 with a 10% router mass budget. Each profile is a separate build. A `-concise` launcher starts that service with a 0.85 default. The base launchers start at zero. Pass `--concise-scale 0` to restore base behavior on a request to an already loaded Concise service. The per-request switch avoids a weight reload. The timing tests measure the remaining cost of running the adapter. See [the operating guide](SWARM.md) for paired launcher and client flags.

`nano-swarm` and `nano-swarm-turbo` retain the protected ten-slot implementation. The additive `nano-swarm-golden` alias and local tag refer to the preserved Q8 path and commit `3254e2a4`. `nano-swarm-stage`, `nano-swarm-stage-turbo`, `nano-swarm-turbo-max` and the swarm Concise aliases select experimental binaries. All profiles share port 8137. A matching server must own it first. Switching precision, slot families or model files requires a new lease.

### Scope of the measurements

- Compare per-chat speed within each workload. The broad 256-visible-token benchmark uses direct answers. The separate reasoning tests include the model’s hidden tokens and stop when an answer completes. The small counts in the time-to-answer columns matter. They exclude unmatched caps and cannot establish a typical gain for unseen queries.
- Context limits include the answer. Fast admits up to 1,048,576 positions per chat for one or two active readers, 524,288 at three, and 262,144 at four. The half-million growth check used one growing slot. Swarm limits each of ten private slots to 250,880.
- The frozen 16K index comparison is in `wave-j2/matched_quality.json` under `exact-batch-j2` and `batch-j2`. Earlier scalar and batched comparisons used different accumulation orders. The later 640/640 claim is for the same index and the same target.
- The single-active-chat diagnostic from the training test used the ten-slot bank. Its unmodified draft already differed from raw on that workload. One raw recall answer hit the cap. The Fast comparisons use the four-slot engine. They have their own replay evidence.
- The original weights remain the source of every rate in the table. Heretic is a separately pinned opt-in model. Compatibility checks cannot establish refusal behavior, accuracy or throughput for that variant.

## Verification record

All paths below are relative to `/srv/dev-bulk/builds/m5n/fast`. This is a local release with no upstream push.

| Check | Evidence |
|---|---|
| Compiler and runtime | `path-a/gate`, `path-b/gate.log`, `path-c/gate`, `swarm4/receipts.sha256`, `spec5/receipts.sha256`. New candidate kernels had a ceiling of 40 vector registers, no spills and at most 24 KiB of text. Earlier frozen binaries have their original resource contracts. |
| Context and isolation | `pi-fixture/manifest.json`, `read1.jsonl`, `wave-3/proof/installed-lease.log` and `final/proof/tests-nano.log`. One shared document was read at 833.11 tok/s including cooling before snapshot reuse. The earlier five-minute four-chat soak completed 50 four-chat cohorts. |
| Verification and scheduling | `WAVES.md`, `path-b/MEASURED.md`, `path-c/MEASURED.md` and `path-a/TTA.md`. These record direct decode, fixed work, speculation and reasoning separately. |
| Ten-slot backport | `swarm4/dispatch.json`, `swarm4/knobs/result.json`, `swarm4/MRI.md`, `swarm4/Scoreboard.md` and `swarm4/promotion.json`. Both staged base tiers missed strict aggregate speed at eight and ten chats. The Q8 rate fell from 98.21 to 96.09 at eight, Turbo from 102.33 to 100.35. Max reached 103.24 at eight and 90.18 at ten. |
| Isolated training | `spec5/training.json`, `spec5/Scoreboard.md`, `spec5/control-check.md` and `spec5/decision.json`. Split of 18 training and nine held-out captures from three question groups plus eight Concise traces. Card 0 peaked at 0.875 GiB. All 606 updates stayed finite. No production weight changed. |
| Shared client regression | `final/legacy/runs/guardedt4/report.json`, `final/proof/legacy-installed.log`, `final/proof/pi-tool-golden.log`. The golden Q8 lease ran the protected server arguments with extra monitoring. Original and staged clients passed routing, isolation, lease, recall and refusal checks across 8, 9 and 10. The installed delegate and Pi tool each answered 10/10. |
| Deployment | `final/proof/installed.json`, `backups/final-20261229-033613`, `final/proof/acp.log` and `final/proof/verify-installed-final.log`. The canonical skill at local commit `d75cd2c` is 38 lines. It reaches 12 symlink paths and the existing Hermes guide. Both agy profiles discovered it. |
| Original release | `PROTECTED.sha256` covers 1,737 files. The check history is in `protected-checks.tsv`. The launchers still select the original binaries. |
| Installed Q8 and Turbo clients | `final/proof/fast-installed-report.json`, `final/proof/fast-turbo-concise-report.json`, `final/proof/fast-delegate.log`, `final/proof/fast-turbo-tool*.log`, `final/proof/shells.log`. Both tiers passed the delegate status, 1/2/4-answer and five-worker refusal checks. The installed Pi SDK completed 1/2/4 on Turbo and two in each Antigravity home, after the earlier Q8 listener had stopped. The local-shell examples used the eight named environments and did not invoke any parent cloud model. |
| Installed Turbo-Max clients | `final/proof/fast-turbo-max-concise-report.json`, `final/proof/fast-turbo-max-delegate.log` and `final/proof/fast-turbo-max-tool.log`. Four clients recalled 12/12 and generated eight 256-token Pi turns. Seven turns exhausted the cap on reasoning. Separate delegate, Pi and SDK smoke requests returned visible answers. |
| Heretic opt-in | `final/logs/swarm-turbo-max.log` and `final/proof/swarm-turbo-max-{heretic,tool,toggle}.log`. The pinned 55,182,847,200-byte GGUF loaded into the staged ten-slot Max service. Mismatched weights and omitted opt-in were refused. Ten numeric checks and both 8- and 10-worker tools passed. This was a short functional check. |
| Hardware release | `final/proof/*-health.json` and `final/proof/preaudit-queue.json`. All owned servers released their queues and the last use of port 8137 ended. All three cards were clear and swap use was zero. |
| Independent review | `final/proof/final-audit.md`. Helium found no critical or high-priority issues. Its rounding question is resolved by the unrounded Turbo M12 times shown above. The four-worker numeric smoke batches took 0.387 s on Q8, 13.676 s on Turbo and 4.168 s on Max. They tested client behavior during state changes and are excluded from the decode benchmark. |
