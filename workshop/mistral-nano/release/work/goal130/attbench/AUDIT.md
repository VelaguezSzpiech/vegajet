# Sparse attention and scheduler audit

**PASS** with 0 P0 and 0 P1 findings. This was an offline audit of the files in goal130 and the reservation owner's Card 0 and three-card logs. The audit ran no GPU, queue or Pi command.

## Attention

The real captures both contain 32,807 unique selected physical KV rows. All rows are causal and within the 250880-row lane pitch. The host recreated each 1,003,520,000-byte image and confirmed that unselected rows were zero. It verified all eight subsets. A separate NumPy calculation decoded all K8 and signed V4 planes and scales in float64, including lane offsets. It recomputed 1,351,680 partials and 10,560 statistics. The largest absolute errors versus the recorded floats were 4.714e-7 for the maximum score, 3.262e-6 for the sum of exponentials and 1.530e-5 for a partial. Relative L2 errors of the partials were 1.0443e-7 for rank 0 and 1.0889e-7 for rank 1. These CPU results check the layout. The measurement harness requires byte identity on device.

The independent report replay processed 2,016 AB/BA timing pairs over seven candidates, two head counts and four widths. All 56 summaries match the raw values. The host compared 7,432,744,704 output bytes across 4,144 warmup and timed dispatches, including all partials and statistics. It also checked the adjacent guard regions. The job reports 59 °C maximum junction, 50 °C HBM, 3.2211 GiB, zero pause and zero release errors.

Trial 6, `l2f2h3.co`, had the smallest maximum of the two rank medians at every width and was faster in 287 of 288 pairs. Both AB and BA median savings are positive in all eight groups. The object SHA-256 is `64b6549ee41eee101285c6ccf5ed7ef9e94496f70c4402079226f6fae7aaf466`. A separate strict gate run returned 41 VGPR, 30 SGPR, 15,408 bytes static LDS, 232-byte explicit arguments and zero scratch. The trial uses zero dynamic LDS. The control uses 24,576 bytes dynamic LDS.

| M | Slower head-count median µs | Paired saving for 6 heads µs | Paired saving for 5 heads µs | Eight-call estimate 6/5 heads ms |
|---|---:|---:|---:|---:|
| 14 | 87.257 | 68.141 | 63.343 | 0.5451 / 0.5067 |
| 15 | 87.172 | 71.991 | 67.197 | 0.5759 / 0.5376 |
| 20 | 109.588 | 99.271 | 90.526 | 0.7942 / 0.7242 |
| 30 | 128.023 | 140.503 | 131.633 | 1.1240 / 1.0531 |

Advance trial 6 to a three-card comparison. The projected savings use eight launches per step. Rank times overlap. The replay covers full 2048-selected, nonpaired, sparse K8/V4 rows with 5 or 6 local heads and 16 complete chunks. The production dispatch must preserve the original fallback for other shapes and partial chunks.

## Scheduler wave

The merit replay verified all 20 speed cohorts, 200 responses of length 256, 3,393 steps, 33,100 lane-round records and 36,803 ODDS records. Per-lane K histograms, tried, hit, accepted, elapsed times and prefix lengths matched. Maximum absolute elapsed error was 0.000496 ms. All 25,600 Q8 token positions matched the prior Q8 control. Of the ten INT8 cohorts, eight were identical to the earlier full-INT8 control. One policy 6 and one policy 8 repeat each varied only on lane 4 at positions 252–256. The first changed position had effective width M7 versus M11 in the old control, crossing the M9 exchange cutoff.

| Policy | Q8 median / min / visible | Q8 normalized saving ms | INT8 median / min / visible | INT8 normalized saving ms |
|---|---|---:|---|---:|
| 5 | 84.1636 / 82.9593 / 14.0337 | 0 | 88.6338 / 87.3127 / 16.0194 | 0 |
| 6 | 84.9051 / 83.0655 / 14.1274 | 0.0327 | 88.3361 / 86.6274 / 15.9111 | -0.1446 |
| 7 | 84.3458 / 83.3975 / 14.1141 | -0.0543 | 87.6045 / 86.5609 / 15.7575 | -0.2126 |
| 8 | 84.8897 / 83.7635 / 14.1039 | 0.0470 | 88.5567 / 87.0129 / 15.9712 | -0.0526 |
| 9 | 85.2376 / 84.1216 / 14.1632 | 0.1486 | 88.1099 / 86.3490 / 15.9561 | -0.1292 |

Keep policy 5 under the 0.5 ms cutoff. The normalized delta compares the time to produce the baseline's tokens per step on rounds with all ten lanes active. The fixed M20/M30 wall times were 17.73550/24.30086 ms for Q8 and 16.75680/22.73037 ms for full INT8. The 1,527 telemetry samples show peaks of 28.38135 GiB per card, 77 °C junction and 67 °C HBM. All 20 pause reports and the final pause counter were zero. The final M30 capture had zero Q8 differences. Release reported zero errors. This speed wave contains no new teacher or recall cohort.

Evidence is in `cpu.log`, `oracle.log`, `card-summary.txt`, `merit_replay.log`, `../att/card.log`, `../merit.log` and `../merit.jsonl`. The timing reporter also rejected deliberately damaged pair order, pair count, release status, pause count and timing summary.

