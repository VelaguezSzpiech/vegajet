# Where the 12.2 ms per kept word go at 1M, and what is left (26 Dec, CPU only)

**Result: no candidate above 1 ms per step after the discount 0.641.** Three are named below with their forecast; none is proposed for a build.

Source: score1m_stack and score1n_stack, three drafted passes at each of four places, whole stack (188 slots, p8). Every place weighs the same. Scripts and logs: `rank1m/` (where.py, gaps.py, unused.py, slow.py, slots_more.cpp/.log).
Section 2 rests on the measured split of look1m since 26 Dec evening; the version before is rank1m/RANK-1M.before-look1m.md.
Mean: 12.21 ms per kept word = 81.9 tok/s; 0.554 steps per word, 22.04 ms per step.

## 1. Parts, ms per kept word (MEASURED, they add up to the wall time)
| part | p1m 1,047,744 | p1m 1,047,936 | pn1m 1,047,744 | pn1m 1,047,936 | mean | mean per step |
|---|---|---|---|---|---|---|
| target step without RAM waits | 8.83 | 9.41 | 11.97 | 8.85 | 9.76 | 17.62 |
| waits for RAM experts | 0.94 | 0.89 | 0.79 | 1.24 | 0.96 | 1.74 |
| waits for Engram | 0.14 | 0.17 | 0.10 | 0.16 | 0.14 | 0.26 |
| draft: waiting for the cards | 0.94 | 1.00 | 1.67 | 0.88 | 1.12 | 2.02 |
| draft: enqueue, read | 0.05 | 0.05 | 0.07 | 0.05 | 0.05 | 0.10 |
| draft: commit | 0.09 | 0.13 | 0.09 | 0.13 | 0.11 | 0.20 |
| host, rest inside the step | 0.04 | 0.00 | 0.08 | 0.00 | 0.03 | 0.05 |
| between steps | 0.02 | 0.03 | 0.03 | 0.03 | 0.03 | 0.05 |
| **sum** | 11.05 | 11.68 | 14.79 | 11.34 | **12.21** | 22.04 |
| steps per word | 0.46 | 0.47 | 0.79 | 0.50 | 0.55 | |
| RAM experts per word | 3.65 | 3.05 | 3.12 | 4.96 | 3.70 | 6.67 |

By step width, all places (MEASURED):
| rows | share of steps | words kept | target without RAM wait | RAM wait (experts) | wall | ms per word from this width |
|---|---|---|---|---|---|---|
| 1 | 47.6 % | 1.00 | 13.17 | 0.80 (2.9) | 16.24 | 4.29 |
| 2 | 16.5 % | 1.70 | 18.41 | 1.58 (5.9) | 22.64 | 2.07 |
| 3 | 20.3 % | 2.24 | 20.98 | 2.50 (9.5) | 26.47 | 2.98 |
| 4 | 10.6 % | 3.30 | 24.52 | 3.40 (13.3) | 31.06 | 1.82 |
| 5 | 2.9 % | 4.46 | 28.12 | 4.04 (16.6) | 35.56 | 0.57 |
| 6 | 2.0 % | 5.58 | 31.09 | 5.43 (23.4) | 40.39 | 0.46 |

Contained in the parts above, not extra:
- Checked words thrown away: 0.72 / 0.92 / 0.87 / 0.46, mean 0.74 ms per word (DERIVED: target time of the width minus that of the words kept).
- Drafts made and then not offered (one-row steps with a draft): 0.39 / 0.28 / 1.23 / 0.40, mean 0.57 ms per word, 1.04 per step.
- One slow pass, the last at p1m 1,047,936: 57 of 86 steps are more than 1.2 ms over the median of their width, 0.88 ms per word in that pass, 0.07 in the mean. It looks like the slow draft1m pass. Cause open.

The logs do not show: the parts inside the target step, which layers wait for RAM, whether a RAM expert is a first use or a repeat, body against head inside the draft wait.

## 2. Gaps above the floor (26 Dec evening: MEASURED split of look1m, replaces the DERIVED one)
Source: the stamped steps of look1m, default program, 1,047,744 words. Rows 1 to 3 from pn1m (rule passed, 149 steps). Rows 4 to 6 from p1m (rule failed; 8, 5 and 3 steps), because pn1m has only two steps of 4 rows and none of 5 or 6: these widths are weak.
Weights: real mix of the four places, 47.6 / 16.5 / 20.3 / 10.6 / 2.9 / 2.0 % for 1 to 6 rows. Launch times MEASURED, floors DERIVED (read.py), dependencies as in the older replay. The replay meets the measured pass within 2 to 3.5 % at every width.
"Gap alone" = the pass gets this much shorter when only this part drops to its floor. This is the same kind of number as in the old table. Old column: DERIVED from older traces.

| part, ms per step | gap alone, new | old | after 0.641, new | by rows 1 to 6 |
|---|---|---|---|---|
| index | 1.22 | 0.90 | 0.78 | 0.82 1.18 1.50 1.97 2.26 2.72 |
| routed gate/up | 1.21 | 1.36 | 0.78 | 0.69 1.35 1.65 2.01 2.03 2.66 |
| attention core | 1.21 | 1.20 | 0.77 | 0.81 1.27 1.32 2.22 2.07 2.27 |
| attention matrices | 1.19 | 1.19 | 0.76 | 0.49 1.59 1.73 1.90 2.79 2.80 |
| host between router and routed launch (floor zero) | 1.19 | not split out | 0.76 | 0.87 1.16 1.48 1.45 1.62 3.95 |
| copies, pushes, waits | 1.09 | 1.06 | 0.70 | 0.97 0.93 1.13 1.49 1.78 2.09 |
| routed Down | 1.09 | 1.06 | 0.70 | 0.67 1.14 1.45 1.76 1.94 2.34 |
| posts, state mix, prepare | 0.97 | 1.04 | 0.62 | 0.74 1.16 1.12 1.23 1.31 1.35 |
| router, head, Engram, other | 0.54 | 0.96 | 0.35 | 0.48 0.50 0.57 0.69 0.81 0.89 |
| front q_a+KV | 0.32 | 0.32 | 0.21 | 0.24 0.31 0.37 0.44 0.63 0.81 |
| shared expert | 0.26 | 0.37 | 0.17 | 0.12 0.46 0.34 0.38 0.38 0.27 |

- The old split was right within 0.15 ms per step, except: index +0.32, router/head/other -0.42.
- The index is overstated: its scan has only the 3.1 us of a launch as floor, but is limited by arithmetic (80 to 89 % busy in clctx's simulation). The scan alone is 0.56 of the 1.22.
- 0.90 of the 1.19 ms of the host are layers that wait for a RAM expert, already in the RAM row of section 1 (do not add). 0.25 are other late layers, partly the stopped host thread in p1m.
- No single part passes 1 ms after the discount, not even at its floor. Gate/up and Down together: 2.30, but their real limit is 1.51, 0.97 after the discount (DEAD_ENDS, clrace3).

### Why this order differs from the one read.py prints (2 to 4 rows)
read.py charges every instant card 0 is busy to card 0's launch, also when the step would wait for something else at that moment. The replay does not. 2 and 3 rows of pn1m, ms per step:
| part | charged gap (read.py, 2 to 4 rows) | gap alone | what the gap is made of |
|---|---|---|---|
| routed gate/up | 2.10 | 1.51 | kernel time above the floor. Slower card: evening out the three cards saves 0.00. No launch start at all would add 0.16 |
| posts, state mix, prepare | 1.96 | 1.14 | about 0.6 hidden behind work of other parts, 0.19 waiting for the partial sums inside post_y, rest kernel time; launch start would add 0.38 |
| attention matrices | 1.77 | 1.67 | kernel time above the floor; launch start would add 0.37 |
| routed Down | 1.47 | 1.31 | kernel time above the floor; slower card 0.02; launch start would add 0.12 |
| index | 1.36 | 1.36 | kernel time above a floor that is too low for the scan; launch start would add 0.19 |

### "posts, state mix, prepare"
- 202 launches per step on card 0 at 2 to 4 rows, five in most layers: state_mix 72 (14.7 us), post_y 72 (15.6 to 18.3), state_prepare 40 (7.9), post_hc 8 (25 to 28), others 10. One row: 130, because state_mix runs inside the matrix launches there.
- The older traces have exactly the same launches with nearly the same times (targetrows2, 2 rows: state_mix 72 x 14.0 us, post_y 72 x 17.2, state_prepare 40 x 7.5). The part is not new. Only the way of charging is.
- state_mix beside or inside a matrix launch (exists for 1 row, and for 6 rows in the old layout, not for p8): even if all 72 launches cost nothing, 0.22 ms at 2 and 3 rows, 0.10 over the mix, 0.06 after the discount. While card 0 mixes, cards 1 and 2 (first one) or the host with the router's result (second one) set the pace.
- post_y and state_prepare lie on the path: 0.48 and 0.19 at the floor. All posts at the floor and without any launch start: 1.35, 0.87 after the discount. Joining post_y, q_a+KV and prepare is already in DEAD_ENDS.

### Candidates of at least 1 ms after the discount: NONE
The limits above are already below 1 ms, so nothing was simulated. Not tried so far, as far as DEAD_ENDS and the notes say, and too small: state_mix with p8 (0.06), post_y with fewer steps inside (at most 0.31).

## 3. The three nearest, all below the limit
| | forecast after 0.641 | refuted if | effort |
|---|---|---|---|
| 1. More slots: 100 full + 223 small per card, in the 412 MB that stayed free | 0.13 to 0.21 ms per word (0.23 to 0.38 per step) | RAM wait per step falls by less than 0.36 ms at the four places | small in code, but the 1 GiB check of the runtime must be relaxed; that is a safety decision, not mine |
| 2. Early fetch (built, off) | 0.18 ms per word (0.33 per step) | drafted step on real prose not at least 0.5 ms faster in the same load | no kernel; port to the stack, one card run |
| 3. Fewer unused drafts | at most 0.07 ms per word (0.13 per step); perfect foresight 0.37 | known: rule settings already tried | none worth doing |

- 1: SIMULATED with the real cache code. RAM fetches fall by 34 % on p12k and 21 % on the four long texts, smaller of count and MB. Slots without any limit would give 72 % and 30 %, that is 0.81 and 0.33 ms per step after the discount. So slots alone can never pass.
- 2: DERIVED. The simulation with 36 slots saved 45 % of the wait; applied to today's 1.74 ms that is 0.78, less 0.27 ms of own work. Every guess right: 1.39, 0.89 after the discount. Against it: on plain steps of man pages it was about 0.17 ms slower (MEASURED, one text).
- 1 and 2 save the same waits, so they do not add up.
- New placement file, only named: resident experts that follow the text cut RAM experts per word from 3.35 to 1.62 on p12k (SIMULATED by clctx), about 0.9 ms per step, 0.58 after the discount. Other texts went either way.

## 4. The trace of the target step
Done: look1m, 26 Dec 17:49 (steptrace/look1m.out). pn1m passes its rule. p1m does not (+4.8 %), so it confirms nothing.
Why p1m costs more with stamps (MEASURED): +103.8 ms over 89 steps, of which 65.5 ms are gaps in the look at the flag (63 %). Without them +1.8 %, without only the 50.8 ms of late waits +2.4 %. The 58 steps without a gap cost -0.01 ms each, the 31 with one +3.36 ms. The verdict stays.
Scripts: rank1m/measured.py, replay.py, host.py with their logs.
