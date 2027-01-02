# Audit of iq1m/merge-stack1, 44921f7f..48860f06 (build stack1r), 26 Dec 2026, clctx
CPU only, nothing changed in clrace3's folders, no card run. Own tests: work/audit_s1/. READ = only read, not tested.

## Requirement by requirement
| | result | evidence |
|---|---|---|
| (a) default, named values, off | met | Real program, dry: nothing named = 188 slots (64 + 124 of 2,498,560), p8. `off` and `off` with 64 + p8 named print the plan of staging b380ba7b, the only new line is SPEC STACK. Launch lists with normal and with p8 matrices byte-identical to staging in 18 of 18 cases (1,200 / 262,336 / 1,047,744, 1 to 6 rows). Plain without the draft model and --chat: same dry output as staging apart from the start line |
| (b) 64 MiB check in every --spec run above 36 slots | PARTLY, see F1 | dspark and both: tested. Two side routes have no verdict. Core diff is ram_cache.hpp only, so the 1 GiB reserve is untouched |
| (c) reopen() | met | below |
| (d) chat behind a state | met | READ, and their tests: 760 words fit at 1,047,552, 761 refused before anything runs; wrong checksum and missing file refused; check time counted from the state on |
| (e) start line | met | compared with the plan in six dry runs; default / named / not set are right |

## The four points to check myself
1. Wait before reopen(). Their tests catch a wait missing on card 0, 1 or 2, each alone (test_chat_run 88 failures, test_spec_pass 1). Own model with the real Cache and KvTail, late launches, late copies: with all waits 0 of 16,440,750 K/V rows and 0 experts wrong; without the wait on card 0 / 1 / 2: 7 / 1 / 5 wrong experts. So the wait is needed and enough in the model. reopen() in the middle of a text: 0 wrong, because every step reserves its rows again before it writes. A prefetch was under way in 58 of 60 reopens: 0 wrong. With an open lease it refuses. The real wait on the card queues is READ, not run.
2. 124 small slots, real model file and placement: no overlap of dense, hot, slots and K/V planes; every RAM expert loaded once at 1,200 and at 1,048,576 words, 36 of a layer held at a time: 0 refused, no part larger than its slot. Small slots took parts of 1,658,880 to 2,498,560 bytes, everything larger went to full ones. 36 of a layer with four prefetches of the next: 2,340 cases, 0 refused.
3. End line for too little memory: it works. dspark() itself on stand-ins: 64 MiB passes, one byte less fails, unreadable fails, 36 slots are not judged. But no test of the branch covers it: with the line switched off test_spec_stack, test_chat_run and test_spec_pass all pass. audit_s1/room.cpp catches it and can be taken over.
4. P8=1 against the p8 arm of =3: same bytes. 36 real matrix parts (layers 0, 2, 20, 39; q_b, output_a, output_b; three cards): =1 and =3 load the same, and normal and back to p8 gives the same bytes. The upload to the card is not part of this; the program reads back only the first and last 4 KB of each part.

## Findings
- F1 (P2, requirement b): no verdict with VJ_SPEC_HUNT=1 (returns before it, READ) and none without dspark/both when more than 36 slots are named (tested with 188: `repeat` and no draft model end ok with one byte too little, nothing is read). Neither route is the default. Fix: read and judge in decode() instead of dspark().
- F2 (P2, test gap): the end line has no test, see 3.
- F3 (P2, speed only): behind a middle text the slots given back stand at the END of the queue. Model, card 0, after 262,144 words: 54 slots empty, and of the next 54 loads 50 threw an expert out although empty slots were left. Bits are not affected; staging gives nothing back at all, so it is no step backwards.
- F4 (P3): reopen() also runs with VJ_SPEC_STACK=off. Launches, slots and matrices are those of staging, but a text behind a long one in the same load has more lent slots than in staging, so other RAM counts and times.

## r1_read.py and r2_read.py
Both self-tests pass (17 and 19 faults). 64 MiB, KL 0.15 and gap 0.5 are the accepted limits; "a tenth / nine tenths" of the lent slots and "more than one word per step" are new ones of the lane. Own faults:
- r2 can FAIL a good run: (i) both draft passes write the words of plain, then nothing is replayed and plain-B is missing; (ii) the second draft pass is cut differently and its replay is compared only in part ("5 of 9 steps EQUAL"). Two passes of one arm usually differ in their number of steps in the old logs, so (ii) is possible. Ask for complete comparisons only from the plain passes, before the run.
- r2 does not look at the program's own end verdict: a log with "prefill comparison FAIL" passes. r1 does. Add it.
- r2 expects 36 memory readings but accepts 33: one lost group goes unnoticed.
- r1 believes the printed PASS: KL 0.4 or gap 0.9 with PASS behind it goes through. It does not look at the filled slots.
None of these lets a wrong default pass by itself; the first two should be changed before R2.

## 176,128 bytes on card 0
It is per opened text, not per step: 43 pages of 4 KiB each time a text is opened, replays included. The count fits exactly at 4 of 4 places with the model's own text (3, 9, 16, 15 openings: 3.00, 9.02, 16.09, 15.07 units). Six runs on a given text show 1 to 4 units more than I count; they also replay for the margins, which I did not count one by one. Same at 12K, 256K and 1M, with 36 to 188 slots. The engine's own block does not grow, so it is outside the arena. Source NOT found; the new "this process alone" figure will show whether it is ours. DERIVED: from the lowest value seen so far (about 487 MB left) about 2,300 openings to the 64 MiB limit. No reason to hold the merge; for a server that runs for days it has to be found first.

## Not shown
Nothing ran on the cards. Speed of the default, a real 1M text and chat with more than 36 slots are open.

VERDICT: PASS for the merge into the test branch, no wrong bits found; before R2 change the two r2 rules, and close F1 and F2 before it becomes the default.

# Second look: 48860f06..94e42954 (build stack1f), 26 Dec 2026, clctx
Only the difference. CPU only, nothing changed in clrace3's folders. Tests: audit_s1/cache2.cpp, plan.cpp, readers2.py.

## 1. Cache (eec190f5, 94e42954): holds
- Real Cache and KvTail, 60 texts of different length in a row per case (new texts and kept states), late launches, late copies. With all waits: 0 wrong K/V rows and 0 wrong experts in all four cases (normal; prefetch directly behind reopen(); reopen() in the middle of a text with and without prefetches).
- Prefetch directly behind reopen(), before the reservation: 60 of 60 texts, none went into a lent slot.
- Wait missing on card 0 / 1 / 2: 402 / 389 / 408 wrong experts. More than before (7 / 1 / 5), because the freed slots are now filled first. The wait matters more now; it is in the code for all three cards.
- F3 closed: behind 262,144 words 54 slots empty, 0 of the next 54 loads threw an expert out (before: 50). Real plan: still 0 refused, no part larger than its slot.
- Loss of slots or a hang: I checked every list in both directions during the runs: every slot in exactly one place, 0 lost, doubled or badly linked. The planted fault that hangs breaks the links in put_first() itself. READ: put_first() only gets slots that a reservation has taken out of the lists before, so the real program does not reach that state; the loop in reopen() removes one prefetch per turn, and a copy that never ends is bounded by the time limit of the copy queue. Not run on the cards.

## 2. Verdict and off (5f5e2dc6): holds
- F1, F2 closed: decode() is the only way into a --spec run and judges behind every return. test_spec_room passes here; clrace3's log shows all seven planted faults caught.
- VJ_SPEC_STACK=off with the draft model: no reopen(), no waits, as staging. F4 closed for these runs.
- P3: without the draft model (none, repeat) `off` has no such effect, reopen() still runs: stack_default() returns before it looks at `off`. Only slots and times, no bits.
- P3: a hunt is read at its start and at its end only, not between its passes.

## 3. Readers
- **R2-1, repair before R2:** yes, a bad run can read as OPEN. In the rule `whole` the search for "peak memory C" gives None when the line is missing, and None now means OPEN. A log without that line reads OPEN instead of FAIL, also when everything else is good. The self-test misses it because it asks `not q[rule]`, which None passes too. Repair: `bool(re.search(r'^peak memory C',t,re.M))`, and in the test `q[rule] is False`. Tried in a copy: self-test passes with the strict question, and 199 of 199 faults planted in OPEN texts read FAIL. In the original 11 of 218 did not, all from this one cause.
- Otherwise OPEN is sound: any DIFFERS, JUMP, missing replay, low memory, missing reading, wrong switches or FAIL of the program stays FAIL. OPEN ends with exit 3, so it does not count as success for a script.
- P3: `own steps` says PASS when one draft replay repeated its words but had no partner; its text then ends "compared bit for bit: []". That PASS means equal words, not equal bits.
- r1_read.py: no third result, KL, gap and filled slots are now checked as numbers. No objection.

VERDICT: PASS for 94e42954. R1 can go. R2 can go once R2-1 is repaired in r2_read.py; the program needs no new build for it.
