# Can the CPU simulator choose good kernel shapes by itself? (2026-12-28)

**Verdict: yes as a shortlist, no as the final judge.** Its pick was within 3 % of the card-best shape in 19 of 21 groups
(median loss 0.6 %, mean 1.3 %, worst 6.9 %; a random pick loses 9.2 % on average). Tool built: `vegajet-ops/shapes.py`.

## Method
- Cases: `/srv/dev-bulk/irongate/cases.tsv`, stored traces replayed with simulator version d6476e8ccf61, CPU only.
- Forecast per case = sum of its launches + the table's extra us. 223 cases, 228 traces, no replay errors.
- Regret = card time of the forecast's pick / card time of the best shape - 1. Pairwise: did the forecast order the two shapes as the cards did.

## Groups used, and why they are the same work
| Groups | Evidence |
|---|---|
| Hy4.1 expert gate/up and down, `c1` kernel, 7-8 group counts each (8 groups) | same kernel and matrix, only the grid; CPU proof "packing exact, N grids proved", card relL2 <= 2.5e-7 (pack_5.log) |
| Hy4.1 Q8 matrices, block/lane variants and group counts (9 groups) | same matrix, all outputs checked against one reference (relL2 ~1.3e-7); card value = median of round_a.log |
| DeepSeek six rows q_b / down, separate vs joined (2) | `same_values_mixm6` CPU check of the joined kernel |
| DeepSeek experts chain vs folded (1) | same input and output, CPU check in clunlock/work/fold (not re-run here) |
| DeepSeek IQ1_S down v9, v11, offs, v12, v13 (1) | same probe and fixtures, bit comparison / down_rel PASS |

## Left out
- `ds row1 dense` (oa, ob, sd, gu, q8): different matrices. `op` single instructions: different work. `qwen4 mix`: one case.
- `hy41 rows`: k1/k4 and lane8/lane12 variants; equal work could not be established.
- `noact_v9`: activation removed, verify FAILs (diagnostic).
- `ro1` expert builds (read-only diagnostics, output not checked) are shown apart: within 3 % in only 3 of 8, pairs 56 % right.
- Single-case families (k_b_w, k_b_s).

## Caveats
- **The down table in cases.tsv mixes probes** (v11 134.3 is from the later `offs` probe; v12/v13 are scaled by 36/38). For ranking I used
  values measured in the same run as v11 (xdown/work/cards/v11-ab-c, v12-ab-c, v13-ab-c; offs from proofs/iq1-down-offsets).
- **Not blind:** the memory-channel constants of the simulator were chosen on part of these measured cases (sim/README.md).
- **Card values are noisy:** the Hy4.1 expert grids rerun at three other value scales differ by 3.1 % median, 6.9 % at p90; Q8 rounds 0.5 % / 2.3 %.
  Against the median of four runs the simulator's expert-grid picks lose 2.8 % on average (only 4 of 8 within 3 %; 0, 5.4, 3.1, 0, 1.1, 9.2, 0, 3.9).
  One other card run picks much better than the simulator (mean loss 0.6 %, 21 of 24 within 3 %). So the grid order is real and the card sees it better.
- No single tie threshold is sharp: a forecast gap of 3-10 % is right in only 78 % of pairs.

## Pairwise accuracy by forecast gap (what the tool prints)
| forecast gap | pairs | order right |
|---|---|---|
| <= 3 % (tie) | 112 | 68 % |
| 3-10 % | 204 | 78 % |
| > 10 % | 185 | 94 % |

Shortlist "all shapes within X of the best forecast": 3 % holds a shape within 3 % of card-best in 20/21 groups (2.0 of 6.8 shapes),
5 % or more in 21/21 (2.7 shapes).

## The tool
`/srv/dev/projects/vegajet-ops/shapes.py` (99 lines), test `tests/test_shapes.py` (9 checks, stand-in forecast, PASS).
`shapes.py PROGRAM --arm '[VAR=x] args' ... [--per-kernel] [--kernel TEXT] [--cwd DIR]`. Runs with a failed, warned or stopped forecast are left out;
it refuses to compare two simulator versions. It cannot check that shapes do equal work.

## Qwen4 demonstration (`mix_tune`, from lanes/mix/src)
- M=30: twins8_3 13.82 us, twins0_3 13.90 (tie), twins10_3 15.09 (+9.2 %). The engine uses twins0_3 at 30 rows: consistent. 0_3 against 8_3 is a card question.
- M=16: no ranking. twins0_3 (fixed 240-group grid, the engine uses it only at 30 rows) reads outside memory at 16 rows, so the probe run is invalid.

## Raw output of the analysis (shapes-data/replay.py, then an.py from shapes-data)
```
hy41 expert grid     hy41 expert 16 gu          n= 8 regret   0.0  random   8.6  card spread  15.0  fc spread  19.5 | picks ['c1', '720'] best ['c1', '720']
ro1 diag             hy41 expert 16 gu part     n= 8 regret   4.5  random   5.8  card spread  18.5  fc spread  17.6 | picks ['ro1', '272'] best ['ro1', '336']
hy41 expert grid     hy41 expert 18 down        n= 8 regret   1.1  random  10.9  card spread  30.3  fc spread  35.4 | picks ['c1', '60'] best ['c1', '120']
ro1 diag             hy41 expert 18 down part   n= 8 regret   5.7  random  12.0  card spread  29.8  fc spread  42.6 | picks ['ro1', '60'] best ['ro1', '120']
hy41 expert grid     hy41 expert 18 gu          n= 8 regret   2.4  random   6.9  card spread  14.3  fc spread  11.1 | picks ['c1', '288'] best ['c1', '720']
ro1 diag             hy41 expert 18 gu part     n= 8 regret   3.0  random   5.7  card spread  29.7  fc spread  16.8 | picks ['ro1', '480'] best ['ro1', '336']
hy41 expert grid     hy41 expert 21 down        n= 8 regret   0.6  random  11.7  card spread  31.0  fc spread  33.3 | picks ['c1', '60'] best ['c1', '120']
ro1 diag             hy41 expert 21 down part   n= 8 regret   0.0  random  14.7  card spread  22.6  fc spread  35.8 | picks ['ro1', '60'] best ['ro1', '60']
hy41 expert grid     hy41 expert 21 gu          n= 7 regret   1.3  random   4.4  card spread  11.0  fc spread  11.4 | picks ['c1', '288'] best ['c1', '720']
ro1 diag             hy41 expert 21 gu part     n= 8 regret   0.0  random   8.6  card spread  18.3  fc spread  16.4 | picks ['ro1', '288'] best ['ro1', '288']
hy41 expert grid     hy41 expert 22 gu          n= 7 regret   6.9  random   8.2  card spread  13.4  fc spread  15.1 | picks ['c1', '288'] best ['c1', '480']
ro1 diag             hy41 expert 22 gu part     n= 8 regret   7.0  random   8.2  card spread  24.3  fc spread  30.7 | picks ['ro1', '336'] best ['ro1', '720']
hy41 expert grid     hy41 expert 23 down        n= 8 regret   0.0  random  17.7  card spread  42.3  fc spread  29.6 | picks ['c1', '60'] best ['c1', '60']
ro1 diag             hy41 expert 23 down part   n= 8 regret   0.0  random  15.7  card spread  35.9  fc spread  21.9 | picks ['ro1', '60'] best ['ro1', '60']
hy41 expert grid     hy41 expert 23 gu          n= 8 regret   1.8  random   6.8  card spread  10.9  fc spread  15.8 | picks ['c1', '336'] best ['c1', '288']
ro1 diag             hy41 expert 23 gu part     n= 8 regret  10.2  random   7.4  card spread  14.7  fc spread   5.7 | picks ['ro1', '720'] best ['ro1', '288']
hy41 q8 kernel+grid  hy41 q8 gate_s             n=10 regret   2.0  random   6.8  card spread  14.9  fc spread  22.3 | picks ['l16', '44'] best ['l8', '44']
hy41 q8 kernel+grid  hy41 q8 gate_w             n=10 regret   0.0  random   6.6  card spread  11.5  fc spread  20.6 | picks ['l4', '88'] best ['l4', '88']
hy41 q8 kernel+grid  hy41 q8 out_s              n= 9 regret   2.4  random   6.5  card spread  14.4  fc spread  27.4 | picks ['l16', '48'] best ['l8', '48']
hy41 q8 kernel+grid  hy41 q8 out_w              n= 8 regret   0.9  random   5.7  card spread  16.8  fc spread  30.5 | picks ['l8', '48'] best ['l16', '48']
hy41 q8 kernel+grid  hy41 q8 q_a                n=12 regret   0.0  random  12.2  card spread  32.4  fc spread  71.1 | picks ['x3', '48'] best ['x3', '48']
hy41 q8 kernel+grid  hy41 q8 q_b_s              n= 8 regret   5.8  random   9.3  card spread  15.1  fc spread  12.4 | picks ['l4', '128'] best ['f8x2', '128']
hy41 q8 kernel+grid  hy41 q8 q_b_w              n= 8 regret   0.0  random  10.0  card spread  19.7  fc spread  16.3 | picks ['f8x2', '88'] best ['f8x2', '88']
hy41 q8 kernel+grid  hy41 q8 v_b_s              n= 2 regret   0.0  random   4.1  card spread   8.1  fc spread   8.9 | picks ['f4x2', '44'] best ['f4x2', '44']
hy41 q8 kernel+grid  hy41 q8 v_b_w              n= 2 regret   0.0  random   3.5  card spread   7.0  fc spread   6.3 | picks ['f4x2', '88'] best ['f4x2', '88']
ds variants          ds experts fold            n= 2 regret   0.0  random   3.2  card spread   6.4  fc spread   3.3 | picks ['iq1_s', 'chain'] best ['iq1_s', 'chain']
ds variants          ds six rows q_b            n= 2 regret   0.0  random   9.5  card spread  18.9  fc spread  20.6 | picks ['q_b', 'joined'] best ['q_b', 'joined']
ds variants          ds six rows down           n= 2 regret   0.0  random  21.6  card spread  43.1  fc spread  46.0 | picks ['down', 'joined'] best ['down', 'joined']
ds variants          ds iq1_s down v9..v13      n= 5 regret   1.5  random  18.5  card spread  61.2  fc spread  41.0 | picks ['down', 'offs'] best ['down', 'v11']

hy41 expert grid groups 8, within 3%: 7, median regret 1.2, mean 1.8, max 6.9; random mean 9.4; random within3 0 {'<3%': '56% of 57', '3-10%': '80% of 87', '>10%': '92% of 66', 'all': '78% of 210'}
hy41 q8 kernel+grid groups 9, within 3%: 8, median regret 0.0, mean 1.2, max 5.8; random mean 7.2; random within3 0 {'<3%': '72% of 82', '3-10%': '86% of 136', '>10%': '98% of 60', 'all': '85% of 278'}
ds variants groups 4, within 3%: 4, median regret 0.0, mean 0.4, max 1.5; random mean 13.2; random within3 0 {'<3%': '50% of 2', '3-10%': '100% of 2', '>10%': '100% of 9', 'all': '92% of 13'}
ro1 diag groups 8, within 3%: 3, median regret 3.8, mean 3.8, max 10.2; random mean 9.8; random within3 0 {'<3%': '48% of 67', '3-10%': '49% of 80', '>10%': '70% of 77', 'all': '56% of 224'}
ALL without diag groups 21, within 3%: 19, median regret 0.6, mean 1.3, max 6.9; random mean 9.2; random within3 0 {'<3%': '65% of 141', '3-10%': '84% of 225', '>10%': '96% of 135', 'all': '82% of 501'}
pairs with forecast difference >3%: 389 right 86%
  ds iq1_s down v9                   card   151.4 fc   142.7
  ds iq1_s down v11                  card   134.3 fc   138.4
  ds iq1_s down offs                 card   136.3 fc   135.8
  ds iq1_s down v12                  card   223.6 fc   191.5
  ds iq1_s down v13                  card   175.3 fc   154.9
  ds experts iq1_s chain             card   165.3 fc   163.5
  ds experts iq1_s chain folded      card   176.0 fc   168.9
  ds q5k six rows down               card    33.6 fc    32.8
  ds q5k six rows down joined        card    23.5 fc    22.5
  ds q5k six rows q_b                card    66.2 fc    63.0
  ds q5k six rows q_b joined         card    55.7 fc    52.3

median-of-4 check
sim pick regret on median [0.0, 5.4, 3.1, 0.0, 1.1, 9.2, 0.0, 3.9] mean 2.8
one card run picking, judged on the x=1 run: mean 0.6 within3 21 of 24

thresholds
3%: pairs called 389 right 86%; shortlist holds a shape within 3% of best in 20/21, within 1% in 18, mean size 2.0 of 6.8
5%: pairs called 312 right 88%; shortlist holds a shape within 3% of best in 21/21, within 1% in 20, mean size 2.7 of 6.8
6%: pairs called 282 right 89%; shortlist holds a shape within 3% of best in 21/21, within 1% in 20, mean size 3.0 of 6.8
10%: pairs called 185 right 94%; shortlist holds a shape within 3% of best in 21/21, within 1% in 20, mean size 3.8 of 6.8

bands by forecast gap
0 0.03 112 68%
0.03 0.1 204 78%
0.1 99 185 94%
```
