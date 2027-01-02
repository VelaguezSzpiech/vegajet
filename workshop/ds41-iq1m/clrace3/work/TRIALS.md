# TRIALS clrace3
25 Dec, all CPU replay, texts held out, no card run:
tail of an old draft / draft beside the step | prose 89.8 -> 89.6 / 90.6 at no cost, 89.4 at +0.5 ms | dropped: first word right 0.55 instead of 0.68 one word later
rows leave at a middle layer | +3.5 % with a perfect verdict at 60 % of the layers | dropped: layer 37 already misjudges 45 % of right words
context words in the draft scores | accepted per anchor 1.581 -> 1.562 | dropped
draft or target state for the choice of rows | loss 0.317 -> 0.332 / 0.335 | dropped (few texts, 24 directions)
other rule for the choice of rows | 88.5 -> 89.8 | dropped, below 2 %
- 25 Dec 14:06 v9held: cancelled by the reset before it started, no measurement.
- 25 Dec track 3: stop-loss account of 6-55 ms, edges on draft and rows, pauses of 2-8 steps after a miss: all worse or equal in the simulation (sim_guard.cpp), not built into the arm.
- 26 Dec 02:55 gudeal2 (card 0, one kernel at a time): gudeal, downtyped, gurowsq1, downtoks: all bit-equal; 1,069 us per pass over the draft mix (DERIVED from MEASURED), forecast 1,306. Next: whole step on three cards with c19/m21.
- 26 Dec 03:05 whole1 (three cards, 1,200 words): the four expert kernels together 949 us per drafted pass over the mix (891 to 994), bits equal, rules hold; one row -118 us. Forecast 890 to 1,069.
- 26 Dec routed experts at 2 to 6 rows, second search: no structure passes, limit 1,512 us per mean step (969 after the gate); causes in NOTES.md, entries in DEAD_ENDS.md.
- 26 Dec audit of clctx-chat 3c51e9c6 (chat2): both repairs proven against the old line; chat2 rc=1, rule 2 (draft rows 18 % apart, limit 5 %) unexplained: FAIL until explained. AUDIT.md, scripts work/audit_chat/.
- 26 Dec chat3 recalculated: ORDINARY (b1 alone UNDECIDED), P1 of clctx-chat answered, PASS. clctx-chat4 279db52d: PASS; old limit 5e-02 still in the start check, test has no two chats in one program. AUDIT.md.
- 26 Dec, CPU: audit merge-dec1 231dd77c, 18 planted faults, 11 caught, 7 missed; launch lists equal without normalisation except explained lines; VERDICT FAIL (chat + auto slots).
- 26 Dec, CPU: audit merge-dec2 ed3ee580: build byte-equal, 7 of 7 old faults caught, 5 of 8 new; table at 1M confirmed; VERDICT FAIL (three preconditions not refused before the cards, repeat check runs VJ_FLOW_OPT).
- 26 Dec, CPU: iq1m/merge-stack1 f71ede7d..48860f06 built and tested (stack default, memory check, slots back for a new text, chat behind a stored state); R1 and R2 ready to submit. NOTES.md.
- 26 Dec, CPU: merge-stack1 94e42954 (F1 to F4 of clctx), readers of R1/R2 corrected before any run, build stack1f. NOTES.md.
- 26 Dec, card: ms1_r2 PASS, ms1_r1 FAIL (rule matrices only) on 94e42954, submitted by main.
- 26 Dec, CPU: 1ac847c0 (--chat says the form of the matrices), stack1g; e75de995 (card memory per text) as its own branch. NOTES.md.
- 26 Dec, card: ms1_r1b PASS (seven rules, stack1g = 1ac847c0), submitted by main. OPEN: answers part at word 159, no margin in the log.
- 26 Dec, CPU: 399a9184 chat checks print the margin where answers part; r1.sh and r1_read.py ready for the first card run of e75de995 with it. NOTES.md.
