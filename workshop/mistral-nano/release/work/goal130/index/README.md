# Exact stacked selector experiment

The existing engine's stacked coarse scan dispatches four full 32,768-column and four full 16,384-column selections per verifier step at 250K. The measured rank-1 baseline is 140.15 us per selector call at M20. Cutting 0.5 ms from that stage alone would require a mean below 77.65 us per call under the same profile. The Card 0 paired screen estimates a possible saving. Only a three-card whole-step measurement can establish that saving.

The candidate uses one 1,024-thread group per row. It keeps four passes over the original monotonic float key and splits each 256-bin histogram into 16 or 32 private shards. A padded stride of 257 spreads equal digits across LDS banks. Each wave has an ordered contiguous range of keys. One bit per stripe per lane records keys greater than or equal to the exact cut. Prefix counts of strict winners and ties are stored separately as two 16-bit integers. Local ballots and the counts of earlier ties emit the first ties required in ascending position order. Paired counts never exceed the 32,768 input positions. The engine's remap kernel, score kernel, causal mask, index schedule and attention summation order stay unchanged.

## Files and validation

- capture.inc is the isolated host instrumentation. It replaces coarse_scan solely for collecting two pairs of real matrices in one untimed verifier step each at M15, M20 and M30. See AUDIT.md and audit.log.
- build and host are independent non-CMake compiler scripts. shared16.co and shared32.co both pass the strict gate, with 42 and 44 VGPR, zero scratch and 16,520 and 32,968 LDS bytes. Rejected register-cache attempts are offline only. Full and partial register caching spilled and were excluded.
- Run ./bench --cpu to test edge inputs against an independent nth_element ordering and both emulated selector layouts. Add ../whole/scores.bin to include all 12 captured matrices. Run python3 -B distribution.py for causal masks and tie statistics.
- job is the guarded one-card launcher for the reservation owner. It validates the existing Card 0 175 W / 1140 MHz lease. The harness requires the real matrices, compares both candidates and the baseline to the CPU ordering including output canaries, and does 41 alternating pairs for each captured matrix. Its output can be summarized with python3 -B report.py card.log.
- validate rebuilds and checks both opt-in patches against the release source, runs strict gates, compares the staged objects against the measured binaries and checks engine syntax. stacked16.patch and stacked32.patch are alternatives. Enable the selected one with M5N_STACKED_SELECT=1 in the packed engine build. The optimization is guarded by lane_step, stacked mode, full fixed row lengths in coarse_scan and topk 2048. The original generic and prefill selectors remain available. No live sources are changed by these scripts.

## Card 0 result

The owner ran job after the 3-card capture. All 12 real matrices, two sets of 16 adversarial rows, the original code object and both candidates agreed exactly with the CPU reference. This covers 532,480 real and 65,536 adversarial selected positions per candidate. Input masks span 1,516–1,517 invalid coarse anchors and 0–7 invalid fine positions, with no nonfinite inputs except the negative-infinity mask. Every real row's exact boundary had multiplicity one. The edge cases separately exercised nontrivial ties. Each measured matrix ran 41 alternating pairs for each of the two candidates, 24 paired comparisons total.

| Shards | M15 ms | M20 ms | M30 ms | VGPR | LDS bytes |
|---|---:|---:|---:|---:|---:|
| 16 | 0.6993 | 0.6952 | 0.6936 | 42 | 16,520 |
| 32 | 0.6895 | 0.6972 | 0.6885 | 44 | 32,968 |

These are projected savings from the sum of median paired differences, assuming four coarse and four fine calls with equal weight on the two captured layer pairs. They exclude effects on other stages or the other two ranks. The smaller variant has a marginal advantage on two widths and closely matches the larger variant on M20. Choose shared16.co for the 3-card comparison. The Card 0 thermal monitor reported a 55 °C guard peak junction, 46 °C sampled HBM, 0.217 GiB peak allocation and zero paused time. See card.log, card-summary.log, cpureal.log, distribution.log, captured.sha256 and SHA256SUMS.
