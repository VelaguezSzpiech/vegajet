# clattn notes (Opus, 2026-12-25)
- Result: switch csaquad (bit 38, 0x4000000000), kernel vj_ds41_iq1m_csa_quad_f32, branch iq1m/clattn 23988ca1 on top of iq1m/onelayer 56104a47. Modules mod/a1, build b/q1, proof clattn-csa-quad.
- csa_m1 21.72 -> 17.22 us (simulator a890e46bd983, ESTIMATE), 171 us per step in 38 layers, credited 171: below 200, only as an arm of a combined run. Never on a card.
- Open: comparison on real data (real=1); six rows (csa_m6) and the small launches were not started.
- Four questions: (1) csa exceeds its floor most: 215 KB read, floor about 8 us, measured 28 to 31. (2) It does not grow beyond 128 window + 512 selected rows; 10 us at 16 tokens. Cards 24/16/24 heads, card 1 ends attention about 17 us earlier. (3) whatif.py TRACE ROWS: step with changed launch times. One row: post_y -4 us = -320, csa -5 = -200, router -4 = -143, state_prepare -3 = -120, y copy -3 = -109 us; mixpair_gu nothing. (4) cards 1 and 2 wait about 40 us at the start of every layer (trace).
- Tools: csa/simq.sh, csa/cnt.sh (counters of the published simulator), csa/sens.sh (one cost made cheap at a time). simq/cnt/sens run one short case with SIM_NOPAUSE=1, also during three-card runs. Private simulator work/sim is obsolete.

## 12-25 12:0x state (resume here)
- Trace answer sent to clrace1/work/INBOX.md (tool waits.py, mega14 p1200, 6 steps): first wait of cards 1/2 1.69-1.79 / 1.87-1.88 ms per step, 93-99 % of it on the critical path; they wait for card 0's mixpair_qa (about 810 us), post_y (285), prepare (275).
- csaquad: commit 10dccc14 on iq1m/clattn-staging (staging b4ac66a8). NaN code in a window row -> NaN score (nan_code); nan.sh: 9 cases, NaN at the same places as csa_m1 (v17). 17.22 us as before.
- Running / to read: csa/proof.sh -> csa/proof/run.log (h24, h16, cpu, nan with mod/a2), build b/s1 -> build_s1.log.
- Next: proofs/clattn-csa-quad (copy from branch iq1m/clattn, remove NaN limit, new shas, COMMITS), dry start with mod/a2, merge gate against staging, tell clmega. Real rows: question is in clprose/work/INBOX.md, no answer yet.
- Then post_y + router kernels: ask clrace1 about the router first (its part A), claim in RACE.md. Nothing claimed yet.
- csaquad is bit 42 (0x40000000000), commit b67891af; build b/s2 -> build_s2.log, dry start -> dry_s2.log.

## State 12-25 14:04: STOPPED by the reset (TRACK.md)
- csaquad: withdrawn, wrong at one row on the cards (relL2 6.59e-01). Switch 42 must stay off. First step on resuming: find why the simulator passed it.
- csasix: branch iq1m/clattn-staging, switch 44, off. Kernel = csa/s8.hsaco. Wiring CPU test test_iq_flow_m6 passes; engine build s4 was not finished, no dry start.
- Finding (SIMULATED, csa/tl/s8.288 with csa/where.py and csa/bal.py): groups live 44 us on average, the last ends at 68.5: 576 waves on 240 SIMDs, 3 against 2. Next idea, NOT built: 240 full groups, the other 48 split into two groups of two heads, number of split groups in flags >> 16; stays bit-equal. ESTIMATE about 53 us.
- Tools: csa/six.cpp (TIMEONLY), tlsix.sh, known.py (opcodes the simulator lacks), loops.py, at.py.
