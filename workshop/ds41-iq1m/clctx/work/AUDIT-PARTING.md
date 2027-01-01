# Audit: 399a9184 on iq1m/chat-parting, only the difference to e75de995 (build stack1pr), 26 Dec 2026, clctx
Read only, CPU only, no card run. TESTED = run by me, READ = from the source. r1_read.py and place159.txt are clrace3's work files, not in the commit.

## Findings
1. **P2, before the reader's verdict counts: a value just above 0.15 can pass quietly** (TESTED). The program judges the exact number, the reader only the printed one with four places. 0.15004 is printed as 0.1500 with "ABOVE THE LIMIT"; `r1_read.py LOG` and `r1_read.py place LOG` both say near tie.
   Repair in judge(): also demand "limit 0.15 one word at a time: NEAR TIE" in the line. The reader's own case for 0.1500 has NEAR TIE in it and stays. The program needs no change.
2. P3: r1_read.py says PASS ("the same words") when chats 1 and 3 agree and the line of the given place is missing (TESTED). r1.sh always asks for the place and the program then prints a line or fails, so only a changed command gets there. Better: OPEN without that line. Within read() a given place with other words than 103764 / 11550 would also count; `place` checks them.
3. P3: `place LOG` takes "prefill comparison PASS" anywhere, also beside a FAIL or GPU FAULT line (TESTED with added lines). The real program prints one such line and FAIL after a fault (READ). Beside the chat-save job, iq_chat_save_read.py refuses such a log.
4. P3: no pause for the heat and no look at the clock between the single steps; only before each pass. For 158 words like a plain answer; load() allows 4,096 words, about two minutes without a pause (DERIVED from six_seconds). Not for this place.
5. P3: no card memory line behind the passes, so "lowest" does not see them. The steps are of the kinds the chats already used.
6. P3, test gap: leaving out row.clear() is not caught. Harmless today: a step without a row for every word is an error in RamSpeculativeTarget::verify (READ).

## What holds
- Only in check runs: the lists of steps and texts are filled only with VJ_CHAT_CHECK, behind the measured time of a message; the passes run behind the last chat. VJ_CHAT_PARTING without VJ_CHAT_CHECK is refused before the cards. Without a check only empty lists and one look at the environment are new (READ; test "nothing of it without a check").
- The place: word k+1 of the answer is chosen by the row behind k equal words, position n0+k-1, and that row is taken. No off by one: planted by me, caught (16 checks). Row number in a step (at-s of w) and the 20 places of steps of 2 to 6 words are right.
- The words, against ms1_r1b.log (TESTED): chats 1 and 3 have 158 equal words, then 103764 (chat 1) and 11550 (chat 3). place159.txt holds exactly the 200 words of chat 1. Text a1 = 1,200 words of messages.txt with the chat marks in it, as the chat read it (context 1,200), same tiles, normal math.
- The margin: best word of all 129,280 minus the lower of the two; a third word above both counts. Margin only between the two: planted, caught. Not finite or short row: not measured.
- The verdict comes from the first pass, one word at a time, in which nothing is undone. Undone steps are only in the second pass; its last row is compared bit for bit with the first pass. Keeping one word of an undone step: planted, caught.
- Time: each pass is refused if its estimate does not fit before the end; then NOT MEASURED, which the reader calls OPEN. Two passes for the place, three more if the chats part again, about 11 s each: r1b was through at 153 of 285 s (from the notes).
- Reader: missing line, two lines, not measured, wrong word number, wrong pair (place), 0.1501, one answer shorter than the other: all OPEN (TESTED or in its own 53 cases, run again).
- An answer of --chat ABOVE THE LIMIT still ends with "prefill comparison PASS": that is as ordered, the line tells it, the reader turns it to OPEN.
- test_chat_run run again: 671 passed. Code of iq_prefill_decode.o compiled from the commit = stack1pr byte for byte (283,001 bytes).

## Not shown
Anything on cards; that 0.15 is the right limit; the exact steps of ms1_r1b (not in its log).

VERDICT: PASS for the program 399a9184; r1_read.py needs finding 1 repaired (one condition, one planted fault) before its near tie counts. No new audit needed for that.
