# BUDGET-100: what 100 tok/s on real prose with drafts at 1M would take

26 Dec 2026, clrace3, CPU only. Nothing here is built into the engine. Labels: MEASURED, SIMULATED, ESTIMATE.

## Result
**100 tok/s as the scoreboard average is not reachable with a dependable margin from the gains we know.** SIMULATED average:

| | tok/s | ms per word |
|---|---|---|
| today (MEASURED) | 81.9 | 12.21 |
| low | 85.3 | 11.72 |
| middle | 90.2 | 11.09 |
| high | 99.1 | 10.09 |

- High needs every assumption at its best at once, including 30 % repaired draft words; DRAFT-STUDY expects 10 to 25 % from training. With 20 % it is 95.6.
- Three of the four places reach 100 in the high case. The novel at 1,047,744 does not (82).
- That one place decides the average: 14.79 ms per word, drafts bring nothing there (plain 14.83).

## How it was computed
- Step times: the step lines of score1m_stack and score1n_stack (188 slots + p8), three drafted passes per place, per width. MEASURED.
- Words: the engine's real draft loop on 8 recorded prose texts. For each place, a share of right draft words was turned (wrong to right or right to wrong) until the replay gave the place's measured words per step. The step time was not fitted: the replay lands within -2.1 to +4.9 % of the measured ms per word. That remaining factor is taken out below. SIMULATED.
- Average: mean of ms per word over the four places, as on the scoreboard.
- Passes of the same place differ by up to 5 tok/s (83.1 to 88.1), so 99 and 100 cannot be told apart in one run.

## 1. Map
Places: A = p1m 1,047,744, B = p1m 1,047,936, C = pn1m 1,047,744, D = pn1m 1,047,936.

| MEASURED | A | B | C | D |
|---|---|---|---|---|
| tok/s | 90.5 | 85.6 | 67.6 | 88.2 |
| words per step | 2.16 | 2.12 | 1.27 | 2.02 |
| ms per step | 23.85 | 24.72 | 18.75 | 22.82 |
| ms per step needed at today's words per step | 21.62 | 21.22 | 12.71 | 20.18 |
| words per step needed at today's ms per step | 2.39 | 2.47 | 1.88 | 2.28 |

The last row is too kind: more words need wider steps, and those take longer. With that included (SIMULATED), share of wrong draft words that must become right for 100 tok/s:

| step gains | A | B | C | D | average |
|---|---|---|---|---|---|
| none | 38 % | 54 % | 71 % | 45 % | **57 %** |
| every step 1 ms cheaper | 26 | 44 | 66 | 34 | 48 |
| every step 2 ms cheaper | 8 | 30 | 60 | 20 | 38 |
| every step 3 ms cheaper | 0 | 13 | 53 | 0 | 22 |
| every step 4 ms cheaper | 0 | 0 | 41 | 0 | 0 |
| those of "middle" | 25 | 38 | 66 | 31 | 47 |
| those of "high" | 2 | 20 | 59 | 5 | 32 |

Without a better draft, every step would have to be between 3 and 4 ms cheaper. No single kernel part is worth 1 ms per step (RANK-1M). Full grid of words per step against ms per step for each place: `budget100/mean.log`.

### Known gains, one by one (SIMULATED, average)
| gain | tok/s | change |
|---|---|---|
| training repairs 10 / 20 / 30 % | 83.9 / 86.6 / 89.5 | +2.5 / +5.7 / +9.3 % |
| draft step 0.21 / 0.55 / 1.0 ms cheaper | 82.6 / 83.9 / 85.7 | +0.9 / +2.5 / +4.6 % |
| RAM waits 19 / 29 / 64 % less (early fetch: discounted / net / every guess right) | 83.1 / 83.8 / 86.2 | +1.5 / +2.3 / +5.3 % |
| RAM waits 52 % less (placement that follows the text, best text only) | 85.4 | +4.2 % |
| no RAM waits at all (bound) | 89.0 | +8.6 % |
| stall repair | about 82.5 | about +0.7 %; 2.7 % at B, 0.4 % at A, 0 at C and D |

### Combined
| case | A | B | C | D | average |
|---|---|---|---|---|---|
| low: 10 % repaired, early fetch discounted | 93.9 | 88.9 | 70.8 | 92.1 | **85.3** |
| middle: 20 %, early fetch net, draft 0.21 ms, stall | 98.6 | 94.8 | 75.0 | 96.6 | **90.2** |
| high: 30 %, RAM waits 75 % less, draft 0.55 ms, stall | 108.0 | 103.1 | 82.4 | 107.8 | **99.1** |
| high, 20 % repaired | 104.7 | 100.0 | 78.6 | 104.3 | 95.6 |
| high, no placement | 106.7 | 102.0 | 81.8 | 106.0 | 98.0 |
| middle, no training | 93.9 | 90.3 | 69.3 | 92.0 | 85.1 |
| high, no training | 99.5 | 95.1 | 72.4 | 98.8 | 89.9 |

Overlaps: early fetch and placement save the same waits, so placement comes first and early fetch acts on the rest (75 % together, not 116 %). Draft, training and stalls run together inside the replay, not added up.

## 2. Draft rule
- **Known part** (unused drafts not made, no wrong row checked), from the logs: 2.60 / 2.95 / 2.91 / 1.77 ms per step at A / B / C / D, mean 2.56. The earlier 2.5 to 2.9 **already was with 188 slots and p8** (source score1m_stack). D is new and lower. This gives 9.83 / 10.26 / 12.47 / 10.44 ms per word, 93.0 tok/s on average.
- **Full bound**: a perfect rule would also offer right words that today's rule holds back. SIMULATED 5.5 / 5.6 / 3.8 / 5.0 ms per step, **104.7 tok/s on average**, 84.7 at C. The known part had left this out.
- **Usable part**: unchanged. The best causal rules bring at most 0.18 ms per step on held-out texts. Those tests did not include the novel tail; at C even never drafting changes nothing (14.83 against 14.79).
- So the rule has room only with knowledge the step does not have. DEAD_ENDS stays right.

## 3. Several candidates per place
- **The 37 % is another number**: the wrong draft word is the main model's second choice in 37 % of misses. The draft's own second word is right in 33 to 35 % of first-word misses, which is 10 to 11 % of all places, and in 28 % of misses over all slots.
- Today's price at 1M: one more row costs 3.7 to 4.1 ms, a kept word is worth 11 to 15 ms. The extra row pays only above a hit chance of 26 to 36 %. The best 10 % of places reach 34 %, all others less.
- ESTIMATE, threshold chosen on the same texts (too kind): 0.00 / 0.00 / 0.14 / 0.01 ms per word. If each hit also brought half a word more: 0.12 / 0.13 / 0.57 / 0.16, 2 % on average.
- The old basis is out of date in price, not in result. The engine also cannot check two words for one position; that would be a rebuild. **Stays dropped.**

## 4. Looser acceptance: ESTIMATE, not built, the user's decision
A draft word would count as right if the main model rates it within the margin of its best word. Basis: the main model's recorded scores for every draft word of the 8 texts.

| margin (logits) | a word at the margin is ... as likely as the best | words per step A / B / C / D | tok/s average | words that are not the exact one | one such word every |
|---|---|---|---|---|---|
| exact, today | | 2.16 / 2.12 / 1.27 / 2.02 | 81.9 | 0 | |
| 0.15 | 86 % | 2.18 / 2.14 / 1.28 / 2.04 | 82.4 (+0.6 %) | 0.5 % | 204 words |
| 0.5 | 61 % | 2.21 / 2.17 / 1.30 / 2.07 | 83.0 (+1.3 %) | 1.1 % | 90 words |
| 1.0 | 37 % | 2.26 / 2.23 / 1.34 / 2.12 | 84.0 (+2.6 %) | 2.2 % | 46 words |

- After the first such word the text is a different one from there on. At 1.0, over 80 % of the answers of 145 words would leave the exact text at each place.
- Reason for the small gain: most wrong draft words are far off, not close. 46 % of the first misses are at places where the main model is over 90 % sure.
- **Recommendation: do not do it.** It gives up the exact text for at most 2.6 %.
- Limit: what follows a loosely accepted word was not recorded. Two assumptions (as recorded; as after a right word) give the same result within 0.2 points.

## 5. Order by gain per effort
| | lever | average gain | effort | refuted if |
|---|---|---|---|---|
| 1 | Stall repair (32d6f026) | about +0.7 %, up to 8 % in the worst pass | built, one card check | slow stretches remain although no late wait falls on processor 15 |
| 2 | Early fetch | +1.5 to +2.3 %, at most 5.3 % | code exists (off), port to the stack, one card run | drafted step on real prose at 1M less than 0.5 ms faster in the same load (RANK-1M). Our own discounted figure, 0.33 ms, would fail this |
| 3 | Training the draft | +2.5 to +9.3 %, largest single lever | training test, then the user's yes for more | on held-out prose fewer than 10 % of wrong words repaired, or no gain on a novel |
| 4 | Draft step | +0.9 % (0.21 ms), +2.5 % (0.55 ms) | 0.55 ms needs seven rebuilds, none above 0.21 | first rebuild under 0.1 ms on the card |
| 5 | Placement that follows the text | 0 to +4.2 %, not on top of 2 | new code, moves experts during the answer | held-out texts lose, as earlier placements did |
| 6 | Several candidates | 0, at most 2 % | rebuild of the step | already refuted at today's prices |
| 7 | Other draft rule | at most 0.18 ms per step | small | already refuted |
| - | Looser acceptance | +0.6 to +2.6 % | small | not lossless, user decides |

**What decides the goal:** training. Below 20 % repaired, 100 is out of reach even with every other gain at its best (95.6 at 20 %). The training test should therefore be judged on a novel as well: at C 10 / 20 / 30 % bring +3.6 / +8.0 / +12.9 %, more than anywhere else, and C is what holds the average down.

## Limits
- Four places from two tails; p1m and pn1m are real tails on a built state, not a read 1M text.
- The recorded texts are short answers without a 1M context. For A, B and D the replay had to make 27 / 22 / 14 % of the wrong words right to match the place, for C 54 % of the right words wrong.
- Words are repaired at random. Real training repairs the easy ones first, so the same share may bring less.
- Widths a place hardly used take their time from a line through the other widths.
- RAM and draft savings are forecasts, none measured at 1M on real prose.

Files: `budget100/` costs.py + costs.log (MEASURED part), gaps.py + gaps.log (scores), sim.cpp + sim.log (replay), mean.py + mean.log (averages, map), second.py + second.log (item 3).
