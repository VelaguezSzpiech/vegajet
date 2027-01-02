# Where the 12.2 ms per kept word go at 1M, and what is left (26 Dec, CPU only)

**Result: no candidate above 1 ms per step after the discount 0.641.** Three are named below with their forecast; none is proposed for a build.

Source: score1m_stack and score1n_stack, three drafted passes at each of four places, whole stack (188 slots, p8). Every place weighs the same. Scripts and logs: `rank1m/` (where.py, gaps.py, unused.py, slow.py, slots_more.cpp/.log).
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

## 2. Gaps above the floor
Parts of the target step are DERIVED: clrace3 stepsplit with the row mix of the four places. It takes traces with older switches (targetrows2, comb2), brought to today's kernels. Its sum is 9.87 against 9.76 measured, which checks the total only, not the split.
Floors: matrix read at 842 GB/s, one FMA per weight and row, 3.1 us per launch, links 6.85 GB/s. For RAM waits, unused drafts and thrown-away words the floor is zero.

| part, gap | ms per word | ms per step | after 0.641, per step | already known |
|---|---|---|---|---|
| routed experts, gate/up 1.36 + Down 1.06 | 1.34 | 2.42 | 1.55 | DEAD_ENDS: limit with known means 1,512 us per step, 969 after the discount |
| RAM expert waits | 0.96 | 1.74 | 1.12 | even with every guess right about 0.9 (section 3) |
| thrown-away words | 0.74 | 1.34 | 0.86 | needs perfect foresight; DRAFT-STUDY: no draft option of +10 % |
| attention core | 0.67 | 1.20 | 0.77 | csarows is in; its floor is not reachable with a known form |
| attention matrices q_b, o_a, o_b | 0.66 | 1.19 | 0.76 | p8 is in; astra1's low-register variants were slower |
| copies, pushes, waits | 0.59 | 1.06 | 0.68 | DEAD_ENDS: small folds, 0.53 ms at 1M |
| drafts not offered | 0.57 | 1.04 | 0.67 | DEAD_ENDS: rule settings bring at most 0.13 |
| posts, state mix, prepare | 0.57 | 1.04 | 0.66 | moving card 0 work is closed |
| draft wait | 0.56 | 1.01 | 0.65 | DEAD_ENDS: at most 1,014 us, 0.55 reachable |

Below 1 ms per step before the discount: router/head/other 0.96, index 0.90, shared expert 0.37, front 0.32, Engram 0.26, commit 0.20.
Only two gaps pass 1 ms after the discount, routed experts and RAM waits, and both only at a floor nobody can reach. The clctx ranking of the row mix found the same: no kernel form left with evidence for 1 ms.
I ran no new kernel simulation; the kernel verdicts above are earlier results of the lanes.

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

## 4. The one trace that would separate the target step
There is NO trace of a two- to six-row step at 1M with the new default. Existing at 1M: targetrows2 (2 to 5 rows, 1,047,856) and comb2, far4, split2-1m (1 and 6 rows, 1,047,920), all before the whole stack.
Wanted: one drafted pass on pn1m at 1,047,744 with the default stack, as an exactness run without a speed claim.
- Today's program writes only steps of 1 and 6 rows: `do_tl` in tools/iq_spec_decode.hpp asks for `n == 1u || n == 6u`. It must take 1 to 6; at most 8 steps per width, as now.
- The draft timeline exists only in arms 36 and 43; it is needed in the default drafted arm.
- Lines per step: rows, words kept, position, begin and end on the host; per launch card, layer, kernel, enqueue, start, end; per RAM expert layer, number, first use or repeat, copy start and end, wait start and end; Engram wait per layer; draft body, head, read and commit with start and end.
- Value: it would replace the DERIVED split in section 2. It saves no time itself. By today's numbers I would not spend a load on it alone, only add it to a run that happens anyway.
