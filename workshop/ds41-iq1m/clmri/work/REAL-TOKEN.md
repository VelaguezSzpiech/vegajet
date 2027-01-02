# What a token of NEW text costs (clmri, 2026-12-24 night)

Labels: MEASURED / DERIVED (computed from recorded routes and measured constants) / ESTIMATE.

## Why the sweep is too cheap
The sweep repeats one step on the same tokens: RAM experts sit in the card cache (cold=0, bytes=0) and the Engram rows come
from the input file. New text pays both.

## 1. RAM experts (CPU, DERIVED)
Routes recorded on IQ1_S exist (not only IQ1_M): iq1s/work/splitS (code, prose) and dsdense/work/qual6 (code, maths, prose,
thinking, German, tool calls; 662-800 tokens each). Scripts: clmri/work/real/sim.py, t1.py-t4.py.
Model: layer wait = max(0, copy time - hot routed compute) + extra cold launches (hot 80 us / cold 25 us one row, 315 / 40 six rows;
ESTIMATE). Copy: host RAM to card 14 / 7 / 14 GB/s; cold experts are split 4/2/3 or 3/2/4 ninths over cards 0/1/2
(compute_expert_slice), so the x8 card is already balanced: one expert costs size/31.5e9 s.

S315.place, 36 cache slots, routes of real text (teacher forced):

| text | RAM experts/token | MB/token | wait us/token | per 6-row step: experts | wait us |
|---|---|---|---|---|---|
| thinking | 2.86 | 19.2 | 480 | 19.1 | 1521 |
| tool calls | 2.18 | 14.5 | 360 | 13.4 | 937 |
| code (qual6) | 1.86 | 11.6 | 283 | 11.1 | 710 |
| maths | 1.05 | 6.9 | 168 | 6.3 | 309 |
| prose (test-prose) | 0.97 | 6.5 | 161 | 5.9 | 356 |
| code (test-code) | 0.22 | 1.5 | 35 | 1.3 | 59 |
| German, prose (qual6) | 0.17-0.18 | 1.1 | 28 | 1.0 | 42-46 |

The cache is larger than 36 slots early in a context: unused KV tail is lent (about 200 more slots, DERIVED from 0.87 GiB/card).
With 236 slots S315 needs 0.50 RAM experts/token (81 us) and 3.0 per 6-row step (155 us).

### Remedies (mean of 8 captures, second halves, unseen by the fit; 36 slots unless said)
| remedy | experts/token | wait us/token | experts/6-row step | wait us/step |
|---|---|---|---|---|
| S315 now | 1.26 | 206 | 7.9 | 553 |
| **S315 refit on all six-domain routes** | **0.39** | **62** | **2.3** | **109** |
| S315 now, 236 slots (short context) | 0.50 | 81 | 3.0 | 155 |
| refit, 236 slots | 0.29 | 46 | 1.7 | 78 |
| refit, no cache at all | 0.76 | 127 | 3.6 | 194 |
| refit, 96 / 192 / 384 slots taken from resident experts | 0.37 / 0.39 / 0.51 | 59 / 62 / 80 | 2.2 / 2.3 / 3.1 | 101 / 107 / 140 |
| draft model reserve 2.4 GiB/card (today's place) | 1.38 | 215 | 8.7 | 542 |
| draft reserve, refit | 1.45 | 232 | 8.8 | 506 |
| perfect expert guess one layer ahead (bound) | 0.39 | 10 | 2.3 | 87 |

- Leave-one-domain-out (the fit never saw that kind of text): 1.38 -> 0.79 experts/token, 8.7 -> 4.8 per six-row step.
- Draft memory costs about +1.1 experts and +170 us per token, +6.5 experts and +400 us per six-row step (against the refit).
- Card 1 in an x16 slot, or replicas on the x16 cards: no gain worth having (the 4/2/3 split already balances the link).
- Prefetch needs a guess of the next layer's experts; the upper bound over the refit is 50 us/token. Not worth building first.
- Placement file ready: clmri/work/real/S315_all.place (13,835 experts, same bytes as S315, engine --dry OK).

## 2. Engram
- Current flow path reads the rows on the host at the start of layers 1 and 14 (step_flow_m6), after the earlier layer's work has been
  waited for: nothing hides. cldraft's 1.1 ms (all reads at once) / 10-12 ms (one by one) is fully exposed there.
- CPU check of EngramRows against the input file rows: bit-equal at positions 16, 1200, 1201, 1500 (MEASURED).

## 3. Cold trace: blocked on integration queue, no measured new-token time yet
2026-12-25 00:07: inherited `new-s315` exited 2 before KFD (pause 6 < 45); cancelled `new-s315all` before allocation for the same cause. Both explained. `step/g3/iq` (82b4e0ac, fresh gate table) rejects explicit 6 on --dry and passes 45 and preflight for both placements. No speed grading or cross-load promotion. These are legacy 26c75802 diagnostics, not the current combined step.

### What one run does
Sweep at position 16 (1 and 6 rows), then 40 new greedy tokens at 16 and at 1200. Each token runs three times: new
(experts and Engram cold), then twice more (cached). Engram pages are dropped from the page cache first. Prompt: fit-code.in.

### Commands (submit when no clmega/clint combined run is waiting; needs 41 GiB free RAM)
Old placement:

    cd /srv/dev/projects/ds41-iq1m/clmri/work
    VJ_DESC="Traces new text to decide whether disk reads or uncached expert transfers account for extra token latency" bash real.sh g3 cold-s315-g3

Refitted placement:

    VJ_DESC="Traces expert misses on the refitted layout to check the predicted count on unseen tokens" PLACE=$PWD/real/S315_all.place bash real.sh g3 cold-refit-g3

Time: ESTIMATE about 250 s of the 300 s limit (about 130 s model load). Short sweep first: the diagnostic re-prefills each anchor, so a long sweep would require four 45 s rests instead of two. Both dry inputs are checked with 45 s; the 1200 block prints last. A run name must be new each time (log: cards/NAME.log). "refused" (rc=5): another run has priority.

### How to read cards/NAME.log
- `MEASURED SPREAD m=1 pos=16 ... median=` : diagnostic only. This is not a speed test.
- `MEASURED GREEDY engram disk row ... max_abs=` : must be 0.
- One `GREEDY pos=... i=...` line per token. `new_us` = the new token; `again_us` = the same step cached; `new_us - again_us` =
  cost of new text. `engram_us=new,again,again`. `cold_experts=new,cached`, `cold_mb`, `cold_wait_us` (host wait for the copies,
  partly hidden under the hot launches, so it can exceed the wall cost), `cold_phase_us` (extra launches). `l1_site_us` = time
  from step start to the first Engram read site = what an early read could hide behind.
- `early=0`: reads start at the layer 1 site (today). `early=1` (odd tokens): reads start at step start. Compare medians of
  `new_us - again_us` between the two, per position block (`pos=` 1200 or 16). Use medians.
- Predicted by section 1: RAM experts per token with S315_all clearly below S315 (held-out 0.39 vs 1.26, but S315_all is now
  fit on ALL captures; the greedy text is new, so it is still a fair test).
- `same_argmax_new_vs_replay` below the token count rejects the comparison. Run `python3 ../src/tools/vj_step_cold.py cards/cold-s315-g3.log cards/cold-refit-g3.log`. Never infer causal speedup from separate cold loads.
