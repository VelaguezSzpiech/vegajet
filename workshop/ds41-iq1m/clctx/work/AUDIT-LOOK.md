# Audit of 33a1c9d1 (iq1m/clprefill-trace, build look1), look.sh, look.py. 26 Dec, CPU only, read only

## Findings
- **P2-1. The stamped step ends about 1 ms too late in the trace.** iq_spec_decode.hpp 589-591: `looked.after()` runs before `over=RamTrace::now()`. It reads /proc/interrupts: MEASURED on the CPU 918 us (median of 400, 95 % 1,052).
  read.py takes `over` as the end of the step and `over - wall` as its start, so the whole window moves. The sum stays equal to the clock, so neither the 3 % rule nor any other check sees it.
  TESTED on steptrace1 with `over` moved by 1,000 us: read.py reports no fault; "host: around" rises by 1.00 ms in every group of rows (first group of pn1m 0.21 to 1.21), the draft part falls. This would falsify the ranking.
  Repair: take `over` before `looked.after()`. One line, new build.
- **P2-2. A host stop before the first look is judged as "write late".** kfd_backend.cpp: mark chain_enqueued, then three doorbells and the host job, only then `look->open()`. If the host stands still there past the flag, the first look finds the flag: lateness large, no gap, normal pace.
  TESTED: judge() on 30 waits of 800 us without a gap says THE WRITE COMES LATE. The same holds for a stop between the last look and the mark host_ready, which is a much shorter stretch.
  Repair: call `open()` directly behind the mark chain_enqueued, so that this time counts as a gap; and `close()` should take one more time stamp. How often it happens: not known.
- P3-1. The place of a gap in time is not recorded. A gap that ended before the flag was written also counts as STOOD if it is half the lateness. Card 1's signal ends 148 us or more after chain_enqueued (MEASURED, steptrace1), so there is room for it. Better: note when the gap ended.
- P3-2. A single load that hangs on the bus looks like a standing host. The counter cannot separate the two; the verdict text should say so.
- P3-3. Ties go to STOOD (15 against 15 equal waits: STOOD). Lost time decides, so one very long wait can outvote 40 (TESTED). Print the count beside the time.
- P3-4. run_delay and forced switches are read after `looked.after()` and the trace write, so they contain both. They decide nothing.
- P3-5. "1.2 us a step" is only opening and closing 40 waits. In addition: about 1.8 ms a step for the two reads of /proc/interrupts, outside the clock, in all drafted passes. RAM copies may go on in that time (INFERENCE), so this run gives no speed figure.
- P3-6. The saved lists.sh compares stack1g with trace1. How lists-look1.log was made cannot be repeated from it.

## Questions of the order
- Off by default: READ, without the variables the pointer is null and no plan exists; one branch per look remains. "36 of 36 lists byte-identical" is their log, not repeated by me.
- VJ_SPEC_FIXED: READ, passes 2 and 3 take over draft or not and the number of rows. The third free decision (stop the draft early by measured times) does not exist here: the DSpark drafter ignores it and always drafts up to the cap.
- After the first other word: a position that is not in the plan takes one row without a draft, until a planned position comes again. The line SPEC FIXED counts the deviations; read.py's 80 % rule catches many of them.
- Wrong rows: READ, no way found. The plan only sets counts; words, checking against the main model and undo are the code of a free pass. I planted no wrong plan myself.
- Counters: they sit in the real wait loop of flow_m6_chain_to_router. A gap is counted once; only the largest one of a wait is kept (two gaps of 390 us in 800: OPEN). A second loop on the same flag, on another path, is not counted; steps without 40 waits are refused. A look costs 32 ns (MEASURED, CPU, with nothing else in the loop).
- /proc/interrupts: outside the clock, yes, but inside the window of the trace (P2-1).
- look.py: the rule is in the file as text and code; under 20 late waits gives OPEN. Not free of a faked side until P2-2 is repaired.
- read.py: 9280c2e7, unchanged, 80 % and 3 % in place.

## Tests run
test_fixed_steps 39 of 39, test_step_trace 30 of 30 (own compile), look.py --test and read.py --test PASS. look.sh itself was not started. No card run.

VERDICT: NOT YET. Repair P2-1 and P2-2 (few lines, new build, same lists check), then it may go to the cards; the P3 points do not block.

# Second look: 33a1c9d1..c1ce0d9b, read.py, look.py. 26 Dec, CPU only, read only

## Program
- P2-1 repaired (READ): `over` is taken right behind the step's own time and before every reading of the measurement. `flush_drafter_commit` and the trace write stay behind it.
  The snapshot for run_delay now also comes before them (P3-4 done). Side effect: in a stamped pass without VJ_SPEC_LOOK this small snapshot now falls outside the clock; in look.sh the counter is on, so there it stays inside.
- P2-2 repaired (READ): `open()` directly behind chain_enqueued, `close()` directly before host_ready with one more time stamp. A stop before the first or behind the last look is a gap (b, m, e). On a refusal the step breaks off anyway, so the missing `close()` there does no harm.
- Nothing else shifted. With the counter off, only null tests remain. Doorbells and the host job now count in ns a look, in all passes alike.
- The waiting for card 0's flags (flagbeside) would count as gap "e". That switch is off in this run.
- Own compile: test_fixed_steps 41 of 41, test_step_trace 30 of 30.

## read.py
- A wrong END is seen, because start = end - clock. TESTED on steptrace1, every step moved: +1,000, +918, +100 and +60 us: both texts refused. -45, -60 and -1,000 us: both refused by the older window check. Unmoved: 0 of 237 steps beside the mark.
- Not seen: +45 us in pn1m, and 1,000 us in 3 of 150 steps (2 %; the number is told). DERIVED effect at most 0.05 ms a step in the first case, 0.02 ms on average in the second. Harmless for the ranking.
- The numbers come from steptrace1 (0.2 to 11 us), and the file says so. 50 us is more than four times the largest value; they can refuse a good run, but not make a bad one good beyond the above.

## look.py
- STOOD counts only the part of the gap behind the signal; a gap that ended before counts nothing. WRITE needs the counter to cover the marks within 100 us a step, so the old fault gives OPEN. Own test PASS.
- Tie: only exactly equal sums give OPEN. 15 waits of 800 against 15 of 801 gives WRITE (TESTED). That is the rule "at least half" as written, but a bare majority is weak: read the printed times and counts with it.
- 144 Hz: period fixed, at least 20 late waits per text, then weighted. The weighting cannot lift a text of under 20.
- Wrong CONFIRMED, SIMULATED with 20,000 draws of 20 waits each: single random stops 0 %, bursts of two 0.04 %, bursts of four 0.7 %, bursts of seven or ten 0 %. In steptrace1 all 145 late waits are separate stops (more than half a period apart).
- Other periods (3.47, 6.90, 6.96, 10, 4, 1 ms): REFUTED. 13.89 ms (72 Hz) gives CONFIRMED, as every multiple of the period must. So CONFIRMED means "the late waits start on this grid", not "the screen is the cause".

## Findings
P1, P2: none. P3, none blocks: near-tie as above; multiples of the period as above.
Launch lists of look2: 36 of 36 byte-identical (their log lists-look2.log, not repeated by me). look2 was not started by me.

VERDICT: PASS for c1ce0d9b, read.py and look.py; nothing has to change before the run.
