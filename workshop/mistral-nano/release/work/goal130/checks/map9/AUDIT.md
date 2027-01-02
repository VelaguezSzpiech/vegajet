# W9 independent offline audit

**Source verdict PASS with 0 P0 and 0 P1. Retain the installed general map.** All checks here use CPU builds, synthetic CPU inputs, existing teacher files and independent replay of the reservation owner's logs. No GPU or Pi command was used by this auditor.

## Map generation and switching

- In-memory reproduction matches gen9.py outputs including budget.cpp, lex/choice.inc and all launch scripts. The independent clean build of budget has SHA-256 a77214d26fef930c94effbb6d28f190e1caadf114255792704384e4d14999573 and matches the measured binary. W9 reuses the full W7 bank.
- lex/family.py reproduces all six local maps from the local Tekken tokenizer and American English dictionary. No prompt or label file enters the generation function. Map selection was informed by prior output coverage. All active maps contain 65,536 ascending distinct IDs in range. The English map drops 20,630 non-ASCII and 5,103 ASCII or special IDs from the installed map. Its 6,176 non-ASCII IDs compare with 26,768 installed and 12,948 mixed. English-language throughput evidence alone cannot establish performance on other languages.
- The four same-shaped maps each occupy 21,856, 21,856 and 21,824 Q8 rows on the three ranks. Host read_roster loads all four and load_mtp copies matching weight and scale blocks into independent immutable rank allocations. Only a single pair of 1-bit buffers per rank is needed. The switching harness adds about 204 MiB per device. It flushes first, replaces the host mapping and active Q8 matrices on all three ranks, repacks the 1-bit buffers and flushes before the next request. This refreshes the 1-bit screen for n<8 and the direct Q8 path for n=8…10. A single-map release would not need any extra draft allocations.
- roster.cpp runs extracted host copy and switch logic over 25,165,824 full-size synthetic Q8 blocks across the four maps and three ranks. It validates scales and row endpoints in every block, Q8 and 1-bit source correspondence, 23 transitions, unchanged-map no-ops, flush counts and four refusal cases. Device calls in this CPU test only record arguments. The actual engine executed on the reservation owner's run.
- With M5N_COW absent, the private fixture is a physical copy per lane. Chunk size is 32. The 143,456-row checkpoint is digest checked, the 8,160-row state is rebuilt by 32-row chunks, and both use independent lane clones. Each short-context sweep clears the prior resident and common match state.

## Speed and acceptance

P5 is the installed map, P15 English, P25 mixed and P35 ASCII, all with K=2 and scheduler 5. P10 is English with scheduler 0 at the stated K. Scheduler 5 applies the production 80% eligibility criterion to the second batch at nine or ten active chats. Scheduler 0 skips that extra batch gate. The 0.80 confidence test remains in both.

Each speed figure is the median of two replays of ten 250K sessions generating 256 tokens each. Visible excludes THINK. Each chat's timed decode starts after its first token. The last column credits acceptance by scaling ten-active step time to the control token yield using sums over rounds with ten active. Positive saves time. A second calculation using raw STEP records independently reproduced the results, including the relative shares of verify and draft time.

| Format | Policy | Median | Slowest | Visible | Ten-active tok/chat/rd | Ten-active draft ms | Saved ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8 | 5 | 89.0338 | 87.2909 | 14.7950 | 1.5424 | 0.9857 | 0 |
| Q8 | 15 | 90.7704 | 89.8650 | 15.0521 | 1.5840 | 0.9910 | 0.3797 |
| Q8 | 25 | 90.8795 | 89.3584 | 15.0392 | 1.5816 | 1.0054 | 0.3255 |
| Q8 | 35 | 90.0063 | 89.0727 | 15.0348 | 1.5730 | 1.0037 | 0.2343 |
| Q8 | 10 K1 | 90.1819 | 88.9415 | 15.1046 | 1.5422 | 0.8961 | 0.2494 |
| Q8 | 10 K2 | 89.3827 | 88.0713 | 14.9677 | 1.6738 | 1.5012 | 0.0473 |
| INT8 | 5 | 93.2062 | 91.8133 | 16.8129 | 1.5509 | 0.9997 | 0 |
| INT8 | 15 | 94.3972 | 92.4478 | 17.0369 | 1.5761 | 1.0050 | 0.1673 |
| INT8 | 25 | 94.3881 | 92.7650 | 17.0867 | 1.5711 | 1.0263 | 0.1338 |
| INT8 | 35 | 94.3622 | 93.1129 | 17.1411 | 1.5719 | 1.0096 | 0.1325 |
| INT8 | 10 K1 | 94.3945 | 92.9242 | 17.1274 | 1.5438 | 0.8857 | 0.1886 |
| INT8 | 10 K2 | 92.6321 | 90.3798 | 16.7332 | 1.6758 | 1.4865 | −0.0875 |

All 30,720 Q8 speed tokens at 250K matched the reference. All 20,480 INT8 scheduler 5 tokens plus all 5,120 INT8 K1 scheduler 0 tokens matched the prior same-format control. Both INT8 scheduler 0 K2 repetitions diverged at the end of one lane when verification crossed the M9 exchange cutoff, first at token 252 lane 4 (M7 vs M11) and token 245 lane 9 (M8 vs M15). These two arms account for all 15 differing tokens out of 61,440 total.

The best 250K saving was 0.3797 ms per ten-active step on Q8 and 0.1886 on INT8. Even with all rounds included, the largest savings remain below 0.5 ms. W8 and W9 are successive below-threshold waves.

## Quality and guard checks

- The six P15 teacher runs cover all 640 positions, widths 1/2/3 and both formats. They seek by time and lane, validate the embedded header, compare each rank's complete logits byte-for-byte, check finiteness and corroborate the device argmax. All 11,520 rank-position comparisons matched the prior full traces. The trace hashes match W7. Recomputing KL using float64 and the stock logits gives top-1 638/640 and mean KL 0.000800194202 Q8, 634/640 and 0.001746869479 INT8.
- P15 recall is exact against the same-format prior control at all 366 Q8 and 560 INT8 tokens per lane. All 20 visible answers contain all three expected facts. No other map gets an independent W9 recall gate.
- Forward-only ABBA probes gave 16.431935/22.300525 ms Q8 and 15.421645/20.733210 ms INT8 for M20/M30. They compare exchange formats and exclude any draft work. Both Q8 probes retained 0/0 oracle differences. Both INT8 probes reproduced 9/18 differences against Q8. Rank 0 time attribution in ms was as follows.

| Format | Dense M20/M30 | Exchange M20/M30 | MoE M20/M30 |
|---|---:|---:|---:|
| Q8 | 6.7840 / 9.0340 | 2.2730 / 3.0600 | 5.0955 / 7.0993 |
| INT8 | 6.6657 / 8.9163 | 1.5691 / 2.0684 | 4.7886 / 6.6850 |

All 12 profiles span 6,840 stages each. Summed stages plus idle gaps agree with each reported span to within 3 μs across 12 profiled steps. The row exchange symbol matches the intended format. The W7 selector, packed score and attention kernels each ran 96 times per profile.

## Shorter contexts and completeness

At 143,479 prompt tokens, English K1 scheduler 0 measured 88.5640 / 87.7529 / 28.5887, K2 scheduler 5 measured 88.4604 / 87.3603 / 28.4217, and K2 scheduler 0 measured 88.2573 / 86.5885 / 28.2340. The first two results use two repeats. K2 scheduler 0 has one arm. All 12,800 output tokens match the reference.

At 8,183 prompt tokens, English K1 scheduler 0 measured 85.4341 / 84.2498 / 0, K2 scheduler 5 measured 86.9082 / 84.8846 / 0, and K2 scheduler 0 measured 85.9333 / 83.5190 / 0. Every 8K output matched its reference. The 8K median visible rate was zero within 256 tokens.

An initial assertion that all 340 responses would report a length stop flagged 143K lane 7. The response reached EOS exactly at position 256 on every one of the five 143K arms, consistent with the earlier reference. The final check verifies those five EOS positions and 335 length stops separately. All 240 official 250K responses reached 256 tokens without EOS.

All 5,677 rounds and 55,281 lane steps reconciled with accepted counts, K histograms, tries, hits and reported elapsed times with a maximum rounding difference below 0.0005 ms. All 23 map changes matched the expected schedule. The 3,255 telemetry samples peaked at 28.592358 GiB per device and 77/68 °C junction/HBM. The engine sampled 78 °C junction, which is the more conservative peak. The 175 W and 1140 MHz monitor checks UE/DE on each sample. All 36 speed and recall cohorts recorded zero pauses. Release reported zero errors.

**Final verdict PASS, 0 P0 and 0 P1.** Keep the general draft map. No expansion or remapping reaches the 0.5 ms/step criterion. No claim is made about multi-turn latency from this wave.

Evidence includes files.log, build.log, roster.log, coverage.log, wave.log, economics.log, path.log, tail.log, recall.log, kl.log, teachers.log, source.sha256, modules.sha256 and logs.sha256.
