# Round 8 — KEEP acac491e VJ_Q4_MOE_SIX=1 opt-in only, park outside the baseline
DERIVED CPU GGUF routes over 40 layers, 64 consecutive English positions, not 118K card histories.
Card 1 FF=192, 842 GB/s. MB and us/step include shared Q8. T4/T8 are routed reads/layer; cap8 is current.
Rows  distinct (range)  T4 / T8       reads/expert 4 / 8    MB 4 -> 8 -> once     floor us 4 -> 8 -> once
16    45.25 (31-67)     56.48/47.78     1.248/1.056           2136 -> 1738 -> 1601   2537 -> 2064 -> 1902
30    64.80 (45-94)     93.62/73.90     1.445/1.140           3603 -> 2730 -> 2269   4279 -> 3242 -> 2694
64    88.90 (66-120)   194.50/151.20    2.188/1.701           7450 -> 5570 -> 3085   8849 -> 6615 -> 3664
64 = two 32 chunks vs global ideal once. Payload, not counters. See COUNT.md, layers*.tsv and cap.log.

## Card 1: the extra columns, not a slow card or different formats
MEASURED from swarm/log/table2.log, 118K, stride2 before stream. `cd work; python3 mri8.py; python3 cause8.py`.
Critical MoE rank 1 in 40/40. Actual up 2393/2864/2406 us. Exported 3296/3773/3323 includes ~783 us of
mix_late0 mislabeled as up by mri/export.py:62-75, plus ~126 us quant. Pure up accounts for 465 us gap.
All cards have the same 24 Q4K/16 Q5K up. Rank 1 runs 1440 vs 1200 groups/layer (192 vs 160 columns);
time per group 0.995 of peers, same pattern separately in Q4K and Q5K. Down has equal grid but six active
blocks vs five, 5% slower; identical-work router, plan, quant and reduction within 4% or faster on rank 1.
FORECAST d6476e8ccf61 single simulated card 160 -> 192: +454 us vs MEASURED +562 up+down (shards8.py).
DERIVED 23.025 -> 23.064/23.085 ms step mean if rotating width to 0/2. Keep 160/192/160. Moving work costs
its recipient: max minus mean is only 342 us even with no overhead. Regrouping changes bits. BALANCE8.md.
MRI classification and forecast drift recorded in work/maintenance/events.jsonl; no shared files edited.

## MEASURED whole model short, TP3, ~2480 tokens, no heat pauses counted
`START='VJ_Q4_MOE_STREAM=1 VJ_Q4_MOE_FRONT=0' nice -n19 bash work/ab.sh moe VJ_Q4_MOE_FRONT=1 'Does quantizing directly in the expert tile and scheduling repeated reads together speed up 30 chats with identical answers?'`
REVERT front8.patch. work/ab_1226-033016.log: 18706 tokens equal. Clean warm 30: 22.07 -> 22.35 ms;
16: 15.06 -> 15.69. Four serial passes and full grid didn't repay fusion; attribution unproven.
FORECAST d6476e8ccf61 -642/-270 us wrong sign. Real routes differ from proxy. No TIME INVALID.

`START='VJ_Q4_MOE_SIX=0' nice -n19 bash work/ab.sh moe VJ_Q4_MOE_SIX=1 'Does using six lanes per expert output and grouping repeated expert reads speed up 30 and 16 chats with identical answers?'`
Local ab.sh adds gpuq verify + work/SCORES.tsv (shared absent/read-only). Six uses latest baseline at first
submission including MIX_FOUR/BF_ROWS and INDEX_LOCAL/SELECT_CUT, AR_SPLIT fixed, no GTT_INPUTS.
Standalone down FORECAST -155 us at 30; combine adjacent chunks for reused experts, singleton tasks last.
4+2 mapping handles ten rows/wave per stripe preserving XOR tree incl missing zero pair. `bash run6.sh` ->
PASS 12 cases; HOST-PASS, widths 160/192 rows 9/16/17/30/32 incl all-same/distinct. sixfinal.gate 38–39 VGPR,
no spills/scratch. FORECAST d6476e8ccf61 old -> new us/step excluding unchanged reduce, routed CPU proxy:
`python3 run6stats.py` one layer times weighted by formats, 30: 4372.3 -> 3901.8; 16: 2761.8 -> 2694.2.
`python3 dist8.py` 6 strata by format and task count: 30 4271.3 -> 3859.2; 16 2832.4 -> 2659.4.
work/ab_1226-040255.log: 18882 tokens equal. 16 clean warm 14.71 -> 14.51. No clean 30 baseline
(110364 and 1 disk reads), so repeated with identical host binary and module (ab8six.sha, ab8sixc.sha).
`START='VJ_Q4_MOE_SIX=0' nice -n19 bash work/ab.sh moe VJ_Q4_MOE_SIX=1 'Repeat the six-lane expert comparison because disk reads affected both 30-chat controls; require identical answers and a clean pair.'`
`cd work; python3 warm.py ab_1226-041214.log` -> EXACT: 19294 tokens compared with an earlier run of the same prompt, 0 runs differ.
Clean warm pair MEASURED 30: 21.43 -> 21.36 ms (-0.07), p95 22.27 -> 22.29. 16: 14.85 -> 14.75 (-0.10).
Both warm pairs zero disk reads. Only one valid pair at 30; difference may be noise. Ignore raw ab.sh averages.
KEEP opt-in only because both medians improved and tokens matched, not a baseline recommendation.
Do not retest alone: -70 us vs -412 forecast. Down split costs a shuffle; advantage smaller than projected.
Host build refreshed from 00616fc5 before submission (first attempt on ec3f3c8c lacked unsplit_rows).
Next: separate a stable reduction change from planner order using matched route histograms from real decode,
and reprice the largest residual against a new trace with MOE_STREAM active. No more 32-column fusion.

LOSSY TOPK_TAIL stays off per coordinator quality. Routed reads saved at (.02 .05 .08 .09 .10) for cap4:
16: 0 22 154 391 678; 30: 0 24 279 636 1127; 64: 0 45 507 1202 2212. Full cap4/8 table tail.log.
Dense Q4 note only: optimistic -306 us bandwidth-only (DENSE.md).
