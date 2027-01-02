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
