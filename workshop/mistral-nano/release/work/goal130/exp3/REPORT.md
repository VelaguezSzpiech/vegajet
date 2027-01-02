# Exact compact expert follow-up

**No new Card 0 screen recommended.** The closest change using existing dispatches is to move the two expert products alongside separate attention stages. It projects 0.467 ms/step over the dominant M15 and M20 cases under deliberately generous assumptions. Removing all contention, eliminating existing overlap costs and splitting work for free would be necessary to claim more. These are CPU estimates only.

Reproduce with `python3 -B pmc.py` and `python3 -B budget.py` from this folder. Inputs are ../sparse7.log, ../step0.log, ../expert/grid.py, ../../ten100.xSt4H2/{routes.py,route.bin,blk10.bin,expm1}. The scripts do not touch the live engine. The baseline uses packed scores, full chunks and FP16 exchange. The archived M10 rank-1 timings below come from ../../ten100.xSt4H2/finalcheck.log.

## Shapes, workgroups and barriers

In sparse7 FP16 scheduler 5, 210 of 318 fully active verification rounds were M15, 91 were M20. The two widths cover 94.7% of the rounds. The other widths are excluded from the weighted estimates. The K1 comparison gave 208 M15 and 112 M20 of 324. All timing projections describe one target step on rank 1, never a sum across ranks.

Step 0 contains distinct expert counts from 1,288 M15 and 1,176 M20 layers. Full IDs are available on an older capture with 28 M15 and 1,092 M20 layers. As in ../expert/GRID.md, match the nearest distinct count to the new distribution. Matching errors average 6.86 and 1.75 experts. M15 is especially uncertain. The table gives means per layer on a 1376-channel rank.

| Metric | M15 | M20 |
|---|---:|---:|
| Measured mean distinct experts | 61.97 | 72.19 |
| Matched distinct experts | 60.31 | 70.57 |
| Items after compact grouping | 70.00 | 74.21 |
| Real products | 150 | 200 |
| Evaluated products | 158.37 | 214.46 |
| Staged activation slots | 158.37 | 223.88 |
| Active up / down waves | 6160 / 3360 | 6531 / 3562 |
| Extra fused row waves | 240 | 320 |
| Early-return up / down waves | 7040 / 3840 | 11069 / 6038 |
| Barrier wave arrivals, excluding peer rows | 21841 | 23155 |

The compact up kernel has three group barriers, the compact down product one. Each item contributes 22 four-wave up groups and three 16-wave down groups. At 1 GHz and 60 CUs, assigning four fully exposed cycles to every such barrier arrival gives 0.041 and 0.043 ms/step. To reach 0.5 ms by removing a single up barrier requires 174 or 164 exposed CU cycles per wave arrival. This is a break-even calculation. The archive has no barrier-wait counter establishing such a stall. The existing final two up barriers protect LDS reuse and a transpose for quantization. Dropping either directly races the data.

## Activation traffic and weights

At an illustrative 425 GB/s, making every staged activation read free gives 0.247 and 0.349 ms/step. Removing only extra rounded slots gives 0.013 and 0.037. These count 22 loads of 864 bytes per up token and three of 1548 per down token including scales. Cache hits reduce actual HBM demand. The projected intermediate writes are another 19.4 and 25.9 MB per step. The previous multiple-tile up experiment already lost on real captures.

The seven archived isolated compact captures predate fused row exchange. Measured SQ_WAVES matches the capacity grid in all 14 cases. SQ_LDS_BANK_CONFLICT equals exactly 132 per staged activation slot for up and 30 for down, regardless of item count. At one exposed cycle per event and the same 1 GHz normalization the implied cost is 0.012 and 0.017 ms/step. Event counts alone cannot determine latency.

Multiplying measured TCC_MISS by 64 gives a line traffic estimate. The two M20 samples had 43 and 39 distinct experts, 51 and 45 groups. Up missed for 24.66 / 22.33 MB versus distinct weight sizes of 24.14 / 21.89 MB. Down missed for 28.58 / 25.54 MB, including activation and output traffic. Even assigning all excess on both sides to redundant weight traffic and erasing it at 425 GB/s gives 0.327 / 0.269 ms/step on these captures. M16 gives 0.194 ms. Repeated groups have substantial cache reuse. Transposing K groups across rows was already screened in ten100.xSt4H2/lanetrial1.log. Neither that variant nor other closed variants were repeated.

## Independent epilogues and attention

Rank 1 sparse7 at M20 measured up 53.62 µs, down plus exchange 81.70 µs and standalone row mix 50.91 µs. Profiling attributes a stage to its final completing kernel. The pick and group labels include independent work. The GDP output collapse already overlaps compact up. The attention preparation already overlaps compact up. The shared FFN up product already overlaps latent exchange. Its collapse and epilogue consume each other's data. All 28 shared collapse and epilogue pairs together cost 0.241 ms. All 32 GDP norms together cost 0.137 ms. Moving GDP up to overlap output tiles would expose collapse and offers about 0.179 ms under perfect overlap using the 13.26 µs mixed-shape tile mean and the 4.33 µs collapse mean as proxies.

The single-queue attention case has four scored layers with two long independent dispatches available, plus four layers with one long chunk each. Preserve all existing selection and attention rules. Let U, D and R be current up, fused down and standalone exchange times. On scored layers give an ideal saving U + D − R by hiding up with scoring and a detached down with attention. On the other four grant the better of hiding all U while retaining fused down, or hiding one product with attention and up to 13.26 µs of the other behind output work. The archived standalone down proxies were 55.36 µs at M16 and 60.64 µs at M20. M15 stage times are interpolated between archived M10 and sparse7 M20. No M15 stage profile was available.

| Zero-contention scenario, ms/step | M15 | M20 | 210 / 91 weighted |
|---|---:|---:|---:|
| Hide all eight attention-layer up products | 0.352 | 0.429 | 0.376 |
| Also detach down on the four scored layers | 0.430 | 0.552 | 0.467 |
| Additionally split unscored down for free to hide 13.26 µs each | 0.483 | 0.605 | 0.520 |

The last row requires a new partial down dispatch, perfectly linear savings in fused down and no added stage latency. It clears the target by just 0.020 ms, or 2.45 µs per attention layer. It ignores the exposed preparation, shared HBM, available workgroup slots and queue issue order. At 48 allocated VGPR per lane the 1024-thread down group consumes 49152 VGPR. The 256-thread full chunk uses 41 VGPR per lane before rounding and 15408 bytes of LDS. Two such chunk groups plus one down group cannot reside together on a 65536 VGPR CU. Perfect overlap is particularly unlikely. Moving both products and splitting down therefore lacks a defensible 0.5 ms/step projection. This is a screen of specific scheduling changes, with no universal bound on other kernel architectures.
