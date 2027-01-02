# Audit: step trace, iq1m/clprefill-trace e4be0f05 (parent 1ac847c0), build trace1, scripts clprefill/work/steptrace/
26 Dec, clrace3. CPU only, read only, no card run. Test programs in /dev/shm. Program: good. Reader: refuses every default run (P1).

## P1. read.py cannot read the default program: every step of 2 to 6 rows is refused
- kind() calls every `dense_q5k*_h_*` launch "shared expert". With the p8 matrices (the default) o_a and o_b run as `dense_q5k_p8_mN_h_f32`, 80 launches a card and step (flow_m6.hpp:1646, launch lists).
- So step() counts 42 attention matrices instead of 118 to 122 and raises Bad. One such step ends the reading of the whole file.
- MEASURED on the CPU: steps built from trace1's own launch lists (p8 = 1, 1,047,744 words, made-up times): 1 row read, 2 to 6 rows "launches of card 0 are not those of 40 layers".
- The reader's own test misses it: its made-up steps have no `_h_` kernel. old.py misses it too: the older trace has no p8.
- Repair: `'_h_' in n and '_p8_' not in n`. With it all six widths are read: 122 attention matrices, 80 shared expert. Own test still 27 of 27. Add the kernel names of the real launch lists to the test.
- The raw trace is not damaged by this; a later reader could still read it.

## P2
1. **A card clock off by 1 ms passes, and so does a missing launch.** The parts add up by construction, so the 3 % rule tests only the cost of the stamps, never the attribution.
   Planted in the made-up run: each card +1 and -1 ms, and one launch gone (gate/up, Down, state mix, q_a, attention matrix, draft head, wait): 13 of 13 not seen, both texts "PASS".
   On the real trace comb2 (1,047,920, 6 rows) card 0 shifted by 1 ms swaps attention core and attention matrices (4.39/4.58 to 4.80/4.61) and moves up to 0.7 ms out of "host".
   Two checks close it, both hold in all 32 steps of comb2: packet numbers per card without a gap; no launch starts before its enqueue time (least 3.4 us after) or ends behind the end mark (least 38 us before).
   With both (2 us tolerance) all six shifts are refused, on comb2 even +50 us; 5 of 7 missing launches are refused. A launch missing at the very edge of the window stays unseen.
2. **The second text will probably fail the 80 % rule without any fault.** Unstamped passes of score1m_stack / score1n_stack, same position, rows and kept words:
   | place | pass 2 against 1 | other pairs | time on common steps |
   |---|---|---|---|
   | pn1m 1,047,744 | 99 % | 81 to 83 % | -1.2 to +1.3 % |
   | p1m 1,047,744 | **44 %** | 42 and 96 % | -2.0 to +2.0 % |
   Reason: the drafter cuts its steps by measured times. Drift alone uses up to 2 of the 3 %. Expect a ranking from pn1m only. Decide before the run: p1m only told, or another rule for it.
3. **A cut second text takes the first one with it.** Planted: pass 3 of text 2 missing ("no time for arm"), killed inside its stamped pass, and one step lost inside timeline_dump (its M lines stay without an S line): all refused as a whole. The allowed 2 % of lost steps therefore works only for windows that never opened.
   If text 2 stops before its stamped pass, text 1 is read. Repair: judge text by text, drop steps without an S line and count them as lost.
   A kill also loses up to 4 MB in the file buffer: flush after each stamped pass (outside the clock).

## P3
- Floors: matrices, 842 GB/s, FMA, experts per width, 3.1 us, core 4.9 us a row, index 7, router 4.7 are those of stepsplit.py, on which RANK-1M rests. One is missing: the post that sends y has +2.99 us a row there. At 40 posts "posts, state mix, prepare" shows about 0.36 ms too much gap at 3 rows (DERIVED).
- The gap is not the one of RANK-1M: there the saving in a replay with dependencies, here charged time x (1 - floor / duration). Do not put the numbers side by side as equal.
- "first use" = first in this pass; the slots are still warm from the pass before.
- A commit sent inside a step without a draft (more than five held rows) is waited for outside the clock in the stamped pass. Rare: 0 of 150 steps at pn1m 1,047,744, 1 to 2 of 95 at 1,047,936 (from the logs).
- Passes 1 and 3 carry no stamps, but their queues run with profiling on (VJ_STEP_TIMELINE=1 holds for the whole program). Compare pass 1 with score1n_stack once.
- Older timeline files (VJ_STEP_TIMELINE_FILE) now have the extra mark "verify over"; readers that expect fixed marks may stop.

## What holds
- **Off:** no window, no signal, no profiling bit (both hang on VJ_STEP_TIMELINE). Per fetch, copy and wait one load and one branch, per step one more, plus up to seven marks that return at once (READ). Launch lists 36 of 36 byte-identical (clprefill's lists.log; read, not repeated).
- **On:** the window opens behind the last commit and closes behind this one, outside the clock, so nothing falls between two steps. Every packet of a card is written once with its number. Each instant goes to one block. Draft launches go by name or by the draft marks; the held commit is sent behind "draft begin" and counts as draft.
- Clocks: two pairs per card and step, best of nine readings, straight line between them, rate checked to 1 %. The offset is not checked (P2.1).
- RAM waits: layer, expert, card, first/again, begin and end are right on the real cache with real link threads; hits count as uses. test_step_trace rebuilt here: 30 of 30.
- Memory: 4,096 copies and a 4 MB file buffer, one tracer per pass. Writing is behind the clock and taken out of the pass time (trace_us). Rings hold 2,048 packets; a target step has at most 912 launches on a card, plus the draft and barriers.
- Time: score1n_stack, ten passes, needed 77 s loading and 133 s work. Eight passes plus writing fit under 280 s (ESTIMATE); about 70 s are left.

## Before a card run
P1 and P2.3 repaired, the two checks of P2.1 added, the rule for p1m settled. All of it is in read.py except the flush. No new program build is needed without the flush.

VERDICT: FAIL for the run as it stands (P1 in read.py, three P2); the program part e4be0f05 PASS.

# Third part, 26 Dec: the reader after steptrace1 (9280c2e7 against read.py.bak-marks 596ecd9b) and the late signal of slow.py
CPU only, read only. Trace read: steptrace1.tsv, 237 stamped steps (pn1m 150, p1m 87).

## 1. The two changes made after the run: both right
- **38 marks.** READ: routed_submitted stands only in flow_m6_ffn_finish_push_async; before an Engram layer (1, 14) the engine takes that way only with the switch `engram` (bit 4), and both default masks have it off. MEASURED: in 237 of 237 steps the marks are, layer by layer, exactly those with layers 0 and 13 without it.
  The new rule asks for the order, not only the number, and for gate/up, Down and a push per layer and card. It is stricter than before.
- **One-row sizes.** MEASURED on every card, 122 one-row steps: 288,000 items once a step, 30,720 items twice, 46,080 items 40 times (shared Down). READ/DERIVED: q5k_row1_shape gives 900 groups of 320 = 288,000 for the third of the output matrix.
- Own test repeated on a copy: PASS, 58 faults.
- **Unchanged (diff):** 80 %, 3 %, TOL (100, 5, 5 us), "ranking from pn1m alone". TOL itself was changed at some time between 16:49 and 16:58 on clctx's audit of 16:48; no hash from before the start of the job proves the minute. No step came near deciding by it: the run was refused for its marks.
- **Could they have favoured a result?** No. Whether a text passes hangs on the S lines and the log (62 % common steps, -1.8 %), and the parts add up to the step whatever the block is called. The second change touches one-row steps only, the ranking takes 2 to 4 rows. Without the changes nothing is read, with them pn1m FAILS the 80 %: no ranking either way.
- Order of events: that no block was looked at before the changes is clprefill's word; the hashes of 16:58:26 and 16:59:48 fit it but do not prove it.

## 2. "The host sees card 1's ready signal late": shown by the trace, the cause is not
MEASURED again with my own script: 145 of 5,256 waits in pn1m are more than 100 us late (0.11 to 1.34 ms, median 0.75), spread over 36 layers; p1m 0 of 3,248. In the other 12 % and 7 % of the waits neither script finds the signal launch by its name; they are not judged. The range "0.4 to 1 ms" is a little too narrow.
- **Clock offset: excluded.** One straight line serves a whole step. In the 76 steps with a late signal the other signals lie at -1.7 to -3.6 us (median of each step), at least 88 % of them within 3 us of -1.8. An offset would move all of them. It would also have to be 2 to 25 times the worst one known for card 0, on a card that is off by 3 us.
- **Card 1 itself late: excluded.** Its next launch starts at once behind the signal launch (0.0 us) in all 145 cases. The card had finished and went on.
- **Stamps and writing: alone they do not bring it about, a share is not excluded.** The writing lies between the steps, outside the clock. p1m has the same stamps and the same writing and no late signal. Pass 1 of pn1m, no window and nothing written yet, is slow too: one-row steps without RAM waits 14.8 to 15.2 ms in its first two thirds, then 13.2 to 13.4; the stamped pass goes 13.5, 15.2, 13.3.
  That this is the same cause is INFERENCE: pass 1 has no marks. Its queues also run with profiling on.
- **What the trace cannot tell:** whether the flag reached main memory late or the host thread did not look. There is one stamp behind the loop and none inside. No RAM thread left a stamp inside a late window, so there is no second witness. run_delay is 2.3 ms for the whole pass against about 100 ms of lateness, so the thread did not wait for a core; an interrupt, firmware or a stalled read would not show.
- **Which flag.** READ: it is card 1's flag and no other. The two extra flags of card 0 are waited for only with `flagbeside`, and both default masks have it off.
- Not a 1 ms timer: the ends of the waits show no clear 1 ms phase (0.24, other periods 0.05 to 0.19).
- Size: the late waits are about 0.9 ms of the 1.5 ms by which one-row steps idle more in the stretch. The rest is open.
- To decide it, if wanted: keep the largest gap between two looks in the wait loop. A large gap = the host stood still; many looks without the flag = the write came late. No launch more. This needs a new build and a load, so only together with another run.

VERDICT: PASS for read.py 9280c2e7 (both changes right, limits unchanged, no result favoured; steptrace1 stays NO RANKING). slow.py: PASS as a measurement, the host sees card 1's signal late; the cause stays OPEN.
