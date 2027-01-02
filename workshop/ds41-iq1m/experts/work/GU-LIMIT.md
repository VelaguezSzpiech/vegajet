# UPDATE 28h — what still limits GU after all the trials

**Correction:** the original 1.0 relL2 was a Down slot miscompile (UPDATE 28g), not typed DST_SEL. The typed GU works and is slow. The adopted hs48 GU is byte-identical to hs42. Use `nice -n19 python3 -B diag.py >diag6.log` in experts/work. Filter: rank 0 median, IQ1_S, no cold_gu (six slots); late MRI except the early t25/wave25. These aren't the all-site means in COMMON. Timings MEASURED; counts and service times DERIVED. `v_` counts are full-path issue proxies, including setup (hs25/28 include the longest publication path), not counters.

| MRI | GU | samples | us | v_/wave | VM reads | vmcnt0 | DS permutes | peak vector us | predicted us at hs39 rate incl stamp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| t25/wave25 | wave23 |140|72.24|2060|168|24|10|45.86|66.6|
| t28/mri28 | wave23 |251|71.68|2060|168|24|10|45.86|66.4|
| t34/mri34 | narrower offsets |251|67.52|1891|162|41|10|42.10|61.3|
| t35/s39 | grouped issue |251|61.12|1891|162|21|10|42.10|61.1|
| t40/s40 | lookahead |251|61.60|1897|162|11|10|42.23|61.3|
| t41/a41 and a42 | gather (each) |252|62.40|1884|82|11|130|41.94|60.9|
| t43/a46 | typed fetch |252|131.04|1254|160|20|130|27.92|41.1|

**Wave ambiguity**: wave23 (hs25) actually won vs hs23 (UPDATE 24). The newer `iq1-wave-gu` (31a8d3ff3b), `iq1-direct-wave` (0f65e046c0) and `iq1-scalar-stream-46` (4947a3bbd5) have **no MRI in the shared sets through hs48**. Neither does hs44's four-row trial: f_hs44.log fails on the broken Down, no real-model timing. Do not treat a verification time that includes uploads as a kernel measurement. `waves` in hs41 was CSA, whose GU was gather. If there are other archives please provide the path.

**Attribution**: the first six sets fall within 10% of one rate fitted on hs39 alone (1193–1223 effective MHz from hs39 on, vs 1725 peak). Fewer VMEM reads, fewer drains, and much more DS traffic with unchanged VALU count did not separate the three fastest LDS decoders. This is consistent with issue plus residual latency, not proof of pure issue saturation. A hard bound: even with zero memory/launch cost, 1884*2304/103500 = 41.94 us for gather and **just the Down inner loop** on IQ1_S adds 20.48 us. Scheduling alone cannot meet 50. 640 trit extracts/conversions plus 160 x adds per wave are 42.5% of GU instructions. They are the right work to remove, but **not via a dependent typed fetch**.

**Model correction for fetch**: issue alone misses by 3.19x. The aggregate typed path delivered 47.19 MB payload/(131.04-1.76) = 365 GB/s or 184320 wave-wide format instructions/129.28 us = 1.43 G/s, including stalls. At 29.9 distinct 64 B lines/half wave (banks.log), even sharing lines across the two reads demands ~353 MB before caching. Equivalently 2.73 TB/s effective line service; reaching 41 us would require ~9 TB/s. This experiment confounds typed conversion throughput with scattered cache service, so neither is separately measured; it does rule out this path. No extrapolation to a faster typed decoder. The global halfword experiment 60c5209, built before the timing arrived, was withdrawn too. See proofs/iq1-formatted/RESULT.md.

**Already built discriminator, not a new variant:** b6e2a3a GU uses 4 KiB LDS as hs48, 992 v_ (22.08 us peak, 32.9 at hs39 rate incl stamp), 210 DS bpermutes (24.79 us total DS proxy incl LUT at peak), 162 VM reads (same as hs39). Take the larger of vector and DS service, not their sum. Scaling both at 1223 MHz gives ~36.7 us incl stamp **if** issue efficiency holds. At 27 VGPR the last partial round, bpermute dependencies and mixed FMA rate are unmeasured; if still near 62 us despite halving issue, test DS/latency rather than more header changes. `m48gu.log` PASS against hs48. It uses no typed fetch and FP32 x. Loss/tails required.

# UPDATE 28d — why GU stopped improving (historical)

**Conclusion:** for full resident IQ1_S GU the first limit to remove is vector issue, especially the 320 trit extracts and 320 converts per wave over the row. Not claiming a hardware-counter attribution. The peak-clock VALU floor alone exceeds the time left for GU after even an ideal current Down. hs39 already covered much of the exposed load latency. More pairing and fewer header requests did not remove the arithmetic. hs43 is the deliberate counterexample (remove both extractions and conversions; risk moving the limit to scattered loads). No new card work requested here.

Reproduce in experts/work: `nice -n19 python3 -B diag.py >diag.log`; `nice -n19 timeout 35 python3 -B banks.py >banks.log`. No card access. Rank 0 MRI medians over positions 1000..1007, only `gate_exps` IQ1_S and no cold phase, so exactly six 768-row slots. Excludes short grids, asymmetric splits and other formats. Full path follows the backedge 20 times (10 paired), skips odd tail and includes active output code. Counts include v_ instructions even for masked output; one issue per simple instruction, peak 60 CU at 1.725 GHz from sealed hw, not a measured clock.

| set | samples | MEASURED hot_gu us incl stamp | DERIVED vector inst/wave | VM reads | vmcnt0 | LUT reads | bpermute | vector floor us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|34|251|67.52|1891|162|41|40|10|42.10|
|39|251|61.12|1891|162|21|40|10|42.10|
|40|251|61.60|1897|162|11|40|10|42.23|
|42|252|62.40|1884|82|11|40|130|41.94|
|43|—|pending|1254|160|20|0|130|27.92|
|44|—|pending|3538.5|121|20.5|80|260|39.39|

DERIVED floor = instructions/wave * 2304 waves / (60*1725), hs44 half the waves. hs42 has 1884 * 2304 * 64 / 47,185,920 = 5.89 instructions/weight. Inner body only GU 179*10*2304/(60*1725)=39.85; Down 92*18*1280/(60*1725)=20.48 on IQ1_S. Even deleting all remaining overhead would not get this pair to 50. Over the row it is 2 projections * 20 blocks * 8 = 320 of each per lane, 640 together, 34% of vector instructions.

**Hold-out calculation.** Fit only hs39: 61.12 less 1.76 adjacent empty stamp, 59.36 us for 1891 instructions/wave, effective 1223 MHz including all stalls. Predict hs40 61.31 us vs 61.60 and hs42 60.90 vs 62.40; errors 0.5%, 2.4%. Ranks 1/2 separately hs39 60.48/60.16 and hs42 60.16/59.84. Not a claim that clocks were identical. hs34 is the exception: first drain BEFORE LUT, second x half and both scales requested late after that, two wait chains per block; grouping them in hs39 removed ~6.4 us with identical vector count. hs40 already had x and all weights in flight before first decode. Halving full drains again only changed when a wait occurred, not whether anything was outstanding at first use. hs42 traded 80 memory instructions for 120 bpermutes. MEASURED p10..90 of hs42 rank 0 60.48..63.2 us. The earlier forecasts based on VMEM counts alone fail.

**Other constraints (DERIVED, not additive):**
- 9.216 MB unique weights/60.64 us net = 152 GB/s vs 862 measured streaming. Inputs 94.37 MB lane bytes, just 20 KiB unique. Already one read pass of weight information. For even a hypothetical 32-way 64-byte interleave, a 1000-byte row stride spans all 256 aligned-to-8 residues modulo 2048 in 256 rows, three complete periods per slot, not one fixed partition. Physical channel hashing and L1 hit rate are unknown; a fixed channel bottleneck cannot be ruled out from timings. The 34→39 change moved time without moving any weight address.
- MEASURED 76,800 real IQ1_S blocks (3.84 MB, both projections, 5 layers, 3 experts apiece). DERIVED mean busiest of 32 banks = 3.421 distinct dwords per 32-lane lookup, p99 5. With 2 turns of 32 lanes per wave and 40 LUT accesses this models 6.09 us of bank service at peak. Even charging two 32-lane reads and two writes for each of 130 bpermutes adds 11.58 us, below the 41.94 vector floor. Not a model of dependency latency. Going from 10 to 130 bpermutes changed time little, inconsistent with port saturation by permutes alone.
- 576 groups x sealed 3.5 ns empty group = 2.02 us. 2304 waves / 60 = 38.4 waves/CU; largest CU count at group granularity 40, under 4.2% imbalance by count. Adjacent empty 1.76 us. Neither dispatch nor simple integer grid rounding accounts for 60 us; last underfilled waves may still stall. hs44 predicts only ~4 us upside at constant effective issue, and has less latency hiding (19.2 waves/CU).
- hs43 issue-only prediction 41.12 us including stamp. But real indices span 29.90 distinct 64-byte table lines per 32 lanes on average. 184320 half-wave lookups * 29.9 *64 = 353 MB line demand before caching even with both typed halves sharing one line. Needs ~9 TB/s cache delivery for that prediction. If it loses despite deleting 630 vector instructions, dependent scattered reads are the likely new cost. Do not count it as a gain before measurement.

## UPDATE 28f — independent alternatives and target gap

MEASURED hs43 failed correctness on first probe (relL2 1.0, coordinator identified missing buffer XYZW selection). Withdrawn. Corrected 5a1ed6e direct typed and e36dbf0 miniature: compared to original objects, only two descriptor bytes change. No performance inference from that failure. Register-pair trials do not use typed loads. `diag.py` now includes all new GU decoders, and `downfloor.py` counts only the paired inner loop of Down. DERIVED, full six-slot step, 1.725 GHz peak, no measured timing:

| GU approach | vector/wave | VM reads | permutes | vector floor us | DS service us (proxy) |
|---|---:|---:|---:|---:|---:|
|hs42|1884|82|130|41.94|17.67|
|mini|1376|162|130|30.63|17.67|
|wave|1433|82|290|31.90|31.91|
|direct-wave|1426|162|170|31.74|21.23|

The last two have nearly identical vector floors. A/B those two to distinguish port/latency cost from issue: one uses 120 more bpermutes, the other 80 more VMEM instructions; same activation and grid. The model does not add service to vector time. For Down IQ1_S hs42/mini/wave/direct-wave inner loop only 20.48/14.69/15.14/16.03 us. IQ2_XXS 22.26 hs42, 16.03 slot-stream, 11.58 wave. IQ2 wave uses 14 bpermutes per iteration in XXS vs 52 v_ instructions: same DS risk. With the new IQ2 wave and IQ1_M slot stream fixed, weighting by 16/4/15/1/4 actual Down layer counts gives 14.96 us for IQ1_S wave or 15.32 direct-wave, excluding slot setup, reduction, writes and all stalls. For an IQ1_S pair the direct-wave combination is already at 47.77 us peak even without that Down overhead. At hs39 effective issue the same instruction count would take 67.4 us before stamps. To reach 50 at that rate requires deleting at least a further 26% of vector work or improving effective issue. Header-only schedule changes cannot deliver that. The next structural lever is sharing activation work across more than a pair of rows WITHOUT reducing the wave count, or changing the representation of the per-8 dot. A rare IQ1_M-only conversion trial was DISPROVED even crediting all 32.06 us/step peak issue at full exposure (refused-m/log).
