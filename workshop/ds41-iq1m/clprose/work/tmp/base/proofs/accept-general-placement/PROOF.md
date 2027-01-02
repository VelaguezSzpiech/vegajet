# Proof: accept-general-placement (held-out general expert placement)

## Problem (MEASURED)
On the held-out prose2 prompt in `accept/work/cards/c3_engram_p2c1_m12.log` (mega12 + S315_draft240GiB):
- D5 verify has 45.86 cold expert misses/step; V3 skip arm still has 15.51 cold misses/step (`cold_misses=1163`, 75 steps) while prose2 runs 60.7 tok/s vs plain 62.8 tok/s.
- Recorded 1,200-token held-out routes (`accept/work/study_ram_experts.log`): the current S315_draft240GiB placement gives M6 misses/step `26.91` on test-prose and `19.11` on test-code at 36 slots; at real 267 us per M6 miss that is `7.18 ms` / `5.10 ms` of copy wait per 6-row step.

## Structures compared on CPU (16 real route traces, UPDATE 118/120 style CPU study)
1. **Prefetch draft-token experts 2.5 ms early** (`oracle_2p5ms`): cuts test-prose M6 misses `26.79 -> 20.54` (`-1.67 ms`) with non-oracle prev-token prefetch at 36 slots, but gives **0 gain at 236 lent slots** and needs target router states that DSpark does not emit; the oracle ceiling still leaves `17.09` misses at 36 slots. Not chosen.
2. **Spare slots follow last 32 tokens (`win32`)** vs LRU: cuts M6 `26.79 -> 21.45` (`-1.42 ms`) at 36 slots, but is **worse than LRU at >=128 slots** (`13.12 -> 13.57` at 128, `9.70 -> 10.55` at 236) and needs an engine cache-policy change whose in-sample misses are the artifact. Not chosen.
3. **General held-out balanced placement (`GEN_ALL_P3`)** built from fit-prose + fit-code + qual6 domains, holding out complete test-prose/test-code/draft-prompt routes: keeps the same capacity (`79,833,968,640 B` vs `79,834,521,600 B`), replaces 621 experts (`12,683` resident vs `12,615`), 0 kernel changes. Held-out test-prose M6 misses `26.91 -> 14.71` (`-3.25 ms` at 36 slots; `-0.61 ms` at 236 lent slots), test-code `19.11 -> 5.33` (`-3.68 ms` at 36; `-0.69 ms` at 236). `ram_tier.replay` at 1M context: test-prose `1288.9 -> 757.6 us/tok` (`-3.19 ms/step` M6), test-code `969.7 -> 290.2 us/tok` (`-4.08 ms/step`).

## Selected change and forecast
`accept/work/S315_draft240GiB_genprose.place` is passed instead of `S315_draft240GiB.place`; every expert stays, no value or rounding changes. Conservatively booked at **450 us per 6-row step** (below the model's 479 us/step short-context gain; long-context route replay shows 3.2-4.1 ms/step).

## CPU verification (`accept/work/cpu_general_placement.log`)
- Placement integrity PASS: 40x384 complete, no duplicates, sizes equal `meta/iq1s_allocation.txt`, binary flags; capacity `79,833,968,640 <= 79,834,521,600 B`.
- Held-out `ram_tier.replay` PASS on test-prose and test-code at ctx=0 and ctx=1048576 (outside_cards_rate and copy_us_mean strictly lower).
- `--dry` arena/layout check PASS (`DRY_RC=0`, 12,683 resident experts, all cards total `31.198 GiB <= 33.823 GiB` cap).

## Card check
Quiet nvme2n1 3-card mega12 run with `prose_p512,prose2,code1` (same arms 15,5,0,12) comparing cold_misses, ms/token and greedy output against `c2_v3_engram_m12` / `c3_engram_p2c1_m12` (S315_draft240GiB). Refuted if misses or ms/token do not fall.

## Card result (MEASURED, `accept/work/cards/c4_genplace_p2c1.log`, rc=0, active check PASS)
`S315_draft240GiB_genprose.place` vs `S315_draft240GiB.place`, arms 5 (D5) and 12 (V3-skip), N=96:
- **code1** (held out): cold misses `110->17` (D5), `93->4` (skip); ms/token `10.871->9.326` (D5, +16.5% tok/s), `10.051->8.466` (skip, +18.7%); skip `96/96 PASS`.
- **prose_p512** (held out test-prose): cold misses `198->139` (D5), `167->90` (skip); ms/token `14.191->13.722` (D5, +3.4%), `11.267->10.866` (skip, +3.6%); skip `96/96 PASS`.
- **prose2** (short story, not supported by fit-prose/fit-code): cold misses `2568->3978` (D5), `1163->2065` (skip); ms/token `28.892->29.293` (D5, -1.4%), `16.465->19.246` (skip, -14.3%); skip `76/96 FAIL` (known M1/M6 rounding tie).
- Cause of prose2 regression: GEN_ALL_P3 over-weights `fit-prose`/`fit-code` (2,000 tokens each) over the 6-domain qual6 corpus; measured q6-domain miss rates rose thinking `0.39->1.07%`, tool-calls `0.32->0.76%`, maths `0.26->0.48%`, german `0.19->0.30%` while fit/test-prose and fit/test-code fell. **Held-out claim confirmed on prose_p512/code1, refuted as a universal placement; next build must balance domain weights (equal token weight per domain) and re-test prose2.**
