# Round 3 — KEEP VJ_Q4_MOE8=1 (proof 4545bcee, implementation 95f5785d)
DERIVED real GGUF CPU reference, 64 consecutive English positions, not 118K card histories.
40 layers; card 1, FF=192; T4/T8 routed tasks per layer; payload includes Q8 shared; 842 GB/s.
Rows  distinct/layer  T4 / T8       reads/expert now    MB/step now -> 8 -> once   floor us/step now -> 8 -> once
16    45.25 (31-67)   56.48/47.78     1.248                2136 -> 1738 -> 1601       2537 -> 2064 -> 1902
30    64.80 (45-94)   93.62/73.90     1.445                3603 -> 2730 -> 2269       4279 -> 3242 -> 2694
64    88.90 (66-120) 194.50/151.20    2.188                7450 -> 5570 -> 3085       8849 -> 6615 -> 3664
64 = two 32 chunks vs global ideal once. At 30: 1,976/2,592 routed layer-experts read once, 339 twice,
277 three or more times; shared read eight times. Payload, not HBM counters. See COUNT.md, layers*.tsv, counts.

## Exact, 95f5785d on qwen4/l-moe, off unless VJ_Q4_MOE8=1 (startup 0 preloads)
9..32 TP3 rows, Q4K/Q5K up, Q5K/Q6K down, Q8 shared. Same grid capacity. Planner packs eight picks
in 16 bytes, one weight read per group (not global once above 8). Eight waves stage 20 KiB up;
DPP mirrors and broadcasts preserve the reduction tree. Down reuses two rows per lane across up to eight tokens.
FORECAST old -> new us/step including planner and unchanged reduce, excluding logits/topk:
16: 3998.7 -> 3817.4 (-181.3); 30: 6656.9 -> 6295.7 (-361.2). At 30 up 3819.7 -> 3562.5,
down 2527.6 -> 2411.2, plan 128.4 -> 140.8. First version without broadcasts saved only 270.2 us:
less HBM traffic but same per-token work; Q5K up local busy fell 34% -> 21% with broadcasts.
Simulated layer 13 CPU picks (64 routed at 30; 46 at 16), both formats weighted by trace frequency.
Synthetic nonconstant plane values; same real routes for both. Early returns before barriers can skew timing.
MEASURED old 118K CSV at 30: up 4009, down incl reduce 2918. No new 118K result.

## MEASURED whole model short, 2480 tokens, 3 cards, scan split 47, no heat pauses counted
`START=VJ_Q4_MOE8=0 nice -n19 bash work/ab.sh moe VJ_Q4_MOE8=1 'Does reading each expert once for up to eight tokens instead of four speed up 30 and 16 chats with identical answers?'`
Local copy of lanes/ab.sh adds gpuq verify and writes work/SCORES.tsv (shared ledger absent/read-only).
work/ab_1226-010701.log: EXACT: 16792 tokens compared with an earlier run of the same prompt, 0 runs differ.
30: 28.48 -> 27.34 ms (29.08/27.88 old, 27.33/27.36 new); 16: 18.41 -> 17.92 (18.49/18.32 vs 17.90/17.95).
Warm pair alone -0.52 ms at 30 vs -0.361 forecast; first control slower. Do not extrapolate 1.14 ms to 118K.
Test binary built clean on 472b9ba2, module identical to k7 (ab3.sha); score '+' from next experiment during queue wait.

## Proof (from work/)
`bash build.sh && bash check.sh` -> PASS 10 cases (9/16/17/30/32, widths 192/160; final FF and output tiles,
all tasks; dpp.log). `bash finalsim.sh` -> BIT EXACT PASS on full grids 16/30, dpp{16,30}.{4,5}.
`python3 tailstats.py` aggregates. `../../kbuild.sh moe vj_q4_moe_l` -> all PASS <=40 VGPR, 0 scratch/spills;
`../../hbuild.sh moe` -> HOST-PASS (gate.log). Tail test `g++ -O2 -ffp-contract=off -std=c++20 -I../src tail.cpp -o tmp/t && nice -n19 tmp/t`
-> PASS 20 tail cases: masks, renormalization, both planners, stale NaN slots.

## Balance, DERIVED from trace_layers.csv (`python3 balance.py`, BALANCE.md)
Keep 160/192/160. Attention exchange waits ~7.14 ms on full layers before experts can start, not fungible.
On the supplied 31.011 ms baseline rotating 192 to card 0 or 2 gives ~31.12 ms. Regrouping the down sum
also changes bits. No change. With newer coordinator scan split, remeasure; no assumption of same waiting.

## Separate LOSSY c7bfe3e2: VJ_Q4_TOPK_TAIL=threshold, off by default
9..32 grouped rows incl prefill. Keep first, drop small normalized weights, renormalize; mask stale slots.
DERIVED routed reads saved over 40 layers (cap4), `python3 tail.py` -> tail.log also has cap8 and dropped mass:
threshold  .01 .02 .03 .04 .05 .06 .07 .08 .09 .10
16           0   0   3   8  22  27  59 154 391 678
30           0   0   2   6  24  36 103 279 636 1127
64           0   0   3  13  45  76 198 507 1202 2212
Tiny tails do not pay. At .09 mean mass lost 11.3%, p95 34.2% (30); coordinator quality test required.
FORECAST .09 alone / with MOE8, us/step incl masking and reduce: 30: 6262.6 / 6041.7 vs 6656.9;
16: 3852.2 / 3675.8 vs 3998.7. Tail PASS compares the two pruned caps, not pruned vs exact.
Dense Q4 design only, DENSE.md: optimistic -306 us bandwidth-only, below threshold.

## Next climb prepared while waiting: work/tile.patch, unmeasured, not part of KEEP
One SiLU wave per up block, one quantization per hidden row, then packed 256-thread down groups.
`cd src; git apply ../work/tile.patch; cd ../work; bash tile.sh` -> PASS 10 cases; HOST-PASS; gate <=40 VGPR.
`python3 sweep.py` FORECAST 30: register SiLU -175 us vs LDS -320, packed down 512 -218 vs 256 -260.
`python3 tiletime.py` combined FORECAST cap8 -> tile incl planner and reduction: 30 6295.7 -> 5681.4 us; 16 3817.4 -> 3472.4 us.
Next A/B: START='VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=0' bash work/ab.sh moe VJ_Q4_MOE_TILE=1 'Does batching activation and quantizing once improve 30 and 16 chats with identical answers?'
