# Audit 2 of the step trace reader: clprefill/work/steptrace read.py 0aba12b9, lists.json fc7b2705, run.sh ddfd6e55
26 Dec, clctx. CPU only, read only, no card run. Against clrace3/work/AUDIT-STEPTRACE.md; the program e4be0f05 was not audited again.

## To repair before the run: the new clock check is tighter than the clock of card 0
- The reader refuses a step, and with it the whole text, if a launch starts more than 2 us before it was queued or ends more than 2 us behind the end mark (TOL).
- MEASURED in older real traces: the clock pairs of card 0 are off by up to 38 us, differently in every window. Cards 1 and 2: 3 us at most.
- drafttrace1 (25 Dec): in 93 of 96 windows the last launch of card 0 "ends" more than 2 us behind the end mark, the worst 51 us. On cards 1 and 2 it ends 6 us before it.
- The 624 step windows of the 21 filled traces in clctx/work/traces pass (least room 11 us at the end, 4 us at the start). That does not carry over: comb2's windows end with the output matrix and at least 37 us of room on cards 1 and 2. A drafted step ends with 40 ring copies on each card
  (launch lists; M6Verify::commit_ring) and then only copies of the kept rows in main memory: about 15 to 30 us for one kept word (ESTIMATE).
- So one unlucky step of about 150 gives "NO RANKING: pn1m was not read", without any fault. The trace file stays, a repaired reader could read it without a new load, but the rule would then be changed after the run.
- Repair: TOL per card, 100 us for card 0 and 5 us for cards 1 and 2. TESTED on a copy: own test passes (53 faults), comb2 is read, shifts of +-1 ms on every card, +-300 us on card 0 and +-100 us on card 1 are refused.
- What it means for the numbers: up to about 0.05 ms a step can stand in the wrong block on card 0. Two blocks closer than 0.1 ms are a tie.

## The findings of audit 1
| Finding | Now |
|---|---|
| P1, p8 kernels | Repaired. 1 to 6 rows, three cards, both forms: 40 core, 120 attention, 80 shared. In the default all 3,636 dense launches of the lists stand where their name says (p8 = attention, others = shared, 409,600 items = other) |
| P2.1, shifted clock | Works, but see above |
| P2.1, missing launch | Works: gaps in the packet numbers are refused, the edge of a window is told as a jump |
| P2.2, second text | Repaired as decided: ranking from pn1m alone, p1m told, confirms only if it passes |
| P2.3, cut second text | Repaired: text by text; steps without an S line count as lost. Flush not done (program unchanged) |
| Limits 80 % and 3 % | Unchanged |

- Kernel names: all 76 of the launch lists have a block, none a wrong one; an unknown name is refused, not guessed. All 25 names of the real draft trace are known.
- Two floors: q_a and KV share one floor by their work items (40,960 : 16,384 = 1,280 : 512 rows, right). o_a with o_b in one launch has the floor of two matrices (right; only without p8, 1 row).
- Lines: S 15 and R 12 columns, M, C, P/A and BARRIER fit the program text field by field (there is no D line: "D" is what timeline_dump writes). SPEC STEP lines read from the real logs score1n_stack and score1m_stack. The SPEC TRACE line was only compared with the program text.
- Marks of the chains: 32/32/24 or 40/40/40 in every real trace at 1,200, 262,000 and 1,047,920 words (only 65,520 differs), so no needless refusal there.

## P3
- pn1m can still miss the 80 % without a fault: pairs of unstamped passes at 1,047,744 share 81 to 99 % of their steps. The limit was fixed before, so it stays; the numbers are then printed but count for nothing.
- Floor of the index scan: 7 us hang on the name wave_score, but the default runs idx_scan. It gets 3.1 us, so the gap of "index" is at most 0.06 ms too large (16 launches x 4 us).
- A p8 launch behind a shared expert without a routed launch between them would count as shared (planted: 119/81, passes, limit 118 to 122). It does not happen in the lists. Safer: '_p8_' in the name = attention, always.
- read.py ends with code 0 also for NO RANKING: read the text, not the code.

Not shown: that a real stamped drafted step passes; there is none yet. lists.json was not built again.

VERDICT: FAIL for read.py 0aba12b9 because of one number: TOL per card (100, 5, 5 us). With it PASS, no further audit needed; lists.json and run.sh PASS.
