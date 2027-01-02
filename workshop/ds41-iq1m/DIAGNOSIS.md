# DIAGNOSIS and repair plan (22:23, coordinator)
Source: MEASURED timeline of all three cards by clstep (flow chain and prebuilt lists 8e886b4b; runs tl16a, tl1200_cv0), split with clstep/work/crit.py. Every microsecond of the step belongs to one part, the parts add up. Floors: clunlock/work/LIMITS.md (one row about 6 ms, six rows about 10 to 11 ms, DERIVED).

**Table renewed 12-25 02:44 by clmega: mega6 f174b892, trace clmega/work/traces/mega6-trace, only steps within 2 % of the untraced medians. The text below the table is from 22:23 and older.**

| Block on the critical path, us per step | 1 row, pos 16 | 6 rows, pos 16 | 1 row, pos 1200 | 6 rows, pos 1200 |
|---|---:|---:|---:|---:|
| dense projections (Q5_K, Q8_0, shared expert) | 4392 | 9873 | 4126 | 9793 |
| routed experts gate/up | 1206 | 5634 | 1194 | 5825 |
| routed experts Down | 1285 | 5846 | 1306 | 6027 |
| state: post_y, hc_mix, prepare | 464 | 1768 | 618 | 2372 |
| overlapping launches (not assigned) | 71 | 801 | 113 | 3659 |
| host | 643 | 834 | 913 | 1136 |
| router and bf16 | 434 | 690 | 727 | 1181 |
| copies and publishing | 773 | 2041 | 763 | 1916 |
| sparse attention, index, union | 455 | 482 | 1991 | 1248 |
| engram, head, rest | 91 | 101 | 76 | 111 |
| waiting for another card | 653 | 1054 | 687 | 497 |
| **sum of the parts** | 10468 | 29121 | 12513 | 33765 |
| **step with tracing** | 10468 | 29121 | 12513 | 33765 |
(One traced step type; "overlapping" is mostly sparse attention next to the shared Down, larger at 1200.)

## What it says
1. Six rows: 23.6 of 37 ms are the three weight kernels: dense 11.0, gate/up 6.5, Down 6.1. They read far below the card's bandwidth, the time goes into decoding weights per row. That is the largest block and decides the draft loop.
2. One row: dense 4.7 ms, then experts 3.2, then many tiny state launches 2.2 (post_y 80 launches of 13.8 us, hc_mix 80 of 11.3, prepare 40 of 17.4), router 0.9, host 0.7. The six-row kernels post_y_m6, hc_mix_m6, prepare_m6, gu_m6 and down_m6 run even for ONE row.
3. Position 1200 costs 3.7 ms more for one row: sparse attention and overlap +2.2, state +0.7, host +0.6, router +0.5.
4. Copies and host turnarounds cost 1.2 ms (one row) and 3.0 ms (six rows). They contain no model arithmetic.
5. Not in these numbers: Engram rows from disk for new text, 1.1 ms (all at once) to 12 ms (one by one) per token (cldraft).

## Repair packages: finish on the CPU first, everything behind a switch
| Package | Lead | Block today (1 row / 6 rows, ms) | Work |
|---|---|---|---|
| P1 dense | clkern, lane attn | 4.7 / 11.0 | decode weights once for all rows, activations in registers, one launch for neighbouring projections |
| P2 routed experts | clunlock with lanes experts, xdown | 3.2 / 12.6 | sum tables and planar layout for IQ1_S and Q1_0 (own kernels for one row where the six-row kernel runs today) |
| P3 state and router | clstate (new) | 3.1 / 6.8 | fuse post_y, hc_mix, prepare, bf16; fewer and fuller launches; own one-row versions |
| P4 launches, host, copies, flags | clstep, lane flow | 1.6 / 3.0 plus overlap | code in card memory, no needless fences, route handling on the card, fewer copies |
| P5 sparse attention at 1200 | clkern, lane csa | about 3 / 8 with overlap | shift from repeated work per position to state kept from the last step |
| P6 one binary with all switches | clmega (new) | | joins P1 to P5 in one tree, checks combinations on the CPU, prepares the single deciding card run |
| P7 prefill | clprefill, lane astra | | tile engine |
| P8 draft loop and Engram reads | cldraft and its lanes | | loop on the cards; Engram reads early and all at once, hidden behind layer 0 |

## Rules for this phase
- Do not sit and wait for a card run. Queue it in the background and go on with the next fix on the CPU.
- Done on the CPU means: numbers equal to the reference on real weights (CPU emulation or host build of the kernel), every address proven inside its buffer, compiled, gates and Iron Rule proof passed with the measured history (UPDATE 74), registers, occupancy and instruction count per weight checked from the ISA against the kernel it replaces.
- Every fix has one runtime switch, default off, that can be changed between two steps of the same process (as VJ_IQ_SWEEP_OPTS does). Announce name, commit and expected microseconds for 1 and 6 rows at 16 and 1200 in clmega/work/INBOX.md.
- clmega runs all switches in one process, alternating step by step, so that one model load decides over many fixes. Single full runs for one fix are the exception.
- Existing telemetry comes first: 559 card logs, CARD-LOG.tsv, TRIALS.md of every lane, the traces in clstep/work and clmri/work/traces. Before building, look whether the idea was measured already, and name the log.
