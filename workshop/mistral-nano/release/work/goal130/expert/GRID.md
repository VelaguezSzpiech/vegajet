# Compact expert scheduling screen

No new hardware load is justified by these estimates. On 862 fully active gated K1 rowdown rounds in repeat.log, 247 were M15 and 311 were M20. The last column weights those 558 rounds. All values below are estimated milliseconds saved per model step.

| Isolated change | M15 | M20 | Weighted |
|---|---:|---:|---:|
| Longest groups first, free ordering | 0.146 | 0.427 | 0.302 |
| All padded products removed, unchanged scheduling | 0.071 | 0.140 | 0.110 |
| Both changes, zero overhead | 0.210 | 0.572 | 0.412 |
| Removing empty workgroups, host-pair slope | 0.023 | 0.036 | 0.030 |
| Removing empty workgroups, maximum observed slope on each side | 0.094 | 0.148 | 0.124 |

The current compact layout packs expert IDs in ascending order into one or more items of at most 4 tokens at M15 and 8 at M20. Odd fan-ins greater than one evaluate an extra slot. Up uses 22 workgroups per item on ranks 0 and 1, down uses 3 plus the fused row exchange. Invalid groups return before weights are read.

## Evidence and limits

Run python3 -B on grid.py, pmcost.py, joint.py and empties.py from this directory. The corresponding logs record the results. All inputs are archived locally under ../ and ../../ten100.xSt4H2/. No kernels, routing or live engine files changed for this screen.

- grid.py reconstructs 28 M15 and 1092 M20 real layer schedules from route.bin. Step 0 has only distinct expert counts for its 1288 M15 and 1176 M20 layers. We reweighted the archival schedules by nearest distinct count, mean absolute errors 6.86 and 1.75 experts. M15 is particularly uncertain because the historical archive covers a single M15 step. Matched schedules average 70.0 and 74.2 items, 8.38 and 14.46 excess dot slots. Crude attribution of all time to the product count gives 0.155 and 0.255 ms. Direct reversal or even/odd assignment gives no gain under the three-token fixed cost sensitivity case.
- pmcost.py reads the seven real block-10 samples and static baseline dispatches from expm1. A fit of SQ_INSTS_VALU to group count and rounded token count gives fixed per-item work equivalent to 2.73 and 3.68 tokens for narrow up/down, 1.80 and 2.24 for wide. Relative residuals stay under 1.6% per family. These are VALU costs, not a model of memory stalls.
- joint.py uses those costs and a queue assigning each workgroup to the next available slot with 60 CUs, six resident up groups and one down group per CU. M20 uses the measured rank-1 timings of 53.74 and 82.99 us per layer in repeat.log. M15 linearly interpolates from the M10 and M20 timings. The calculation assigns all measured time, including fused peer work, to the expert schedule. It gives the table above. A mathematically divisible queue would give a 0.562 ms weighted upper estimate for sorting only. Real blocks have indivisible work and the free ordering estimate is 0.302 ms. No claim is made that this model bounds a different kernel architecture.
- empties.py holds the kernel, sample and active group count fixed, using pulA.log and expm1 limits greater than or equal to nitems. The same active iterations run once. Across 20 sample/side/strip combinations the extra idle up waves add five VALU instructions per wave, down adds zero. TCC misses are nearly unchanged and LDS conflicts are unchanged. Theil-Sen slopes across equal-work limits extrapolate the median and maximum host-pair rows above. Up examples are narrow groups only. Device timestamps give smaller maximum-slope estimates of 0.047 and 0.073 ms. The archived persistent loop had additional overhead and lost. No persistent or dead-end variant was rerun.
