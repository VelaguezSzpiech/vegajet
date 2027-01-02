# Audit 2: loop guard in the recorder (fc5ba07d, build rec2) and the plan for loads 2 to 5

26 Dec 2026, clctx, CPU only, stood still during card runs. Nothing changed in clprefill's folders. Judged: PLAN.md db7b909d, fit.py baf85990, rec.sh b5656a88, texts.json 578d1bb8 (all checksum files OK). Earlier audit: clrace3/work/AUDIT-RECORD.md. clrace3 has also looked at the same change (entry in clprefill's INBOX, PASS); I read that only after my own tests.

**Short:** nothing stands against loads 2 to 5. One point must be repaired before `fit.py base` runs on an unseen text (P2-1).

## Findings
**P2-1. The unseen texts are scored before the final judgement.** `fit.py base all` includes them, and make_base prints words per step and wrong share of today's draft for each. PLAN.md section 9 says they are judged once, at the end. `final` needs these base files, so the step cannot simply be left out. Repair: base for train and settings only; the unseen ones inside `final`, or without printing. No recording depends on it. clrace3 found the same.
**P3-1. Fit A does not check the halves.** Plan: A starts only with 11,000 words AND 10 texts in each half. The code checks 11,000 at A, and the 10 texts only when a half is fitted (TESTED). Matters only if 6 or more texts of one half are missing.
**P3-2. The limit holds only for the part list `train`.** `fit.py train RUN .. train,settings` starts with 100 words (TESTED). The plan never calls it that way; a refusal would close it.
**P3-3. 290 s is the end for pauses, not for writing.** READ: a text begins only if it should end by 284 s; pauses end at 290 s; nothing stops the writing itself.
- If a pause ends just before 290 s with cool cards, reading and writing go on and can reach the 300 s of card.sh. Longest single pause in load 1: 8.5 s, so unlikely. Finished files are whole.
- If the time runs out inside a pause, the program ends with an error. So a text that never began is no fault, a text that began and ran out of time still is one.
**P3-4. The test does not see it if the writing does not end.** With the `break` removed all 51 checks still pass; the file is the same, only time is lost (420 instead of 224 words written). The build does end: its log says "ended after 224 words".
**P3-5. Old numbers in PLAN.md:** section 4 "Loads: 2", "19 to 22 of 22 texts", "limit 1 GB"; section 8d "24 training texts"; section 2 "4 of the 28". Section 12 holds (4 loads, 11 texts, 1.2 GB, 31 texts).

## 1. Off = same program: PASS
- iq_prefill_decode.o rebuilt from fc5ba07d: byte-equal to rec2 (fdf43e18). It is the only object that differs from rec1 and from the parent look2. The object with the launch lists is therefore the one that gave 36 of 36 equal lists in the first audit; not run again.
- Dry runs without the switch, four settings, one of them with VJ_SPEC_RECORD set but empty: output equal to staging 746a6dad and to the parent.
- rec.sh 2, 3, 4 and 5 --cpu: all pass, 11 texts each.

## 2. Loop guard: PASS
- No word choice: READ. The guard reads the written words behind a finished step and can only end the loop.
- Cut, own program (60 random texts, random step lengths, loops of 1 to 60 words): 39 with a loop, 48 files kept, 12 under 150 words without a file, **0 wrong**. Compared: every row with its position, words, best word of each row, steps, and the place of the cut with my own version of the rule and with fit.py.
- test_draft_record with rec2's objects: 51 checks pass. Planted faults:

| fault | caught |
|---|---|
| one row too many; rows cut at the front instead of the end | yes, yes |
| one word too many; one chance too many | yes, yes |
| steps behind the cut kept | yes |
| limit 17 or 15 instead of 16 | yes, yes |
| cut one word late | yes |
| 100 instead of 150 words | yes |
| writing does not end | **no** (P3-4) |

## 3. Time and real faults: PASS, with P3-3
- READ: a text without time is named and skipped, the program ends without an error.
- READ: still an error: rows and words that do not match, a written word that is not the best of its row, a number too large, no chances for a row, a file that exists or cannot be written. TESTED here: the existing file.
- ESTIMATE: 154 to 169 s per load at load 1's 12 s a text plus the longer reading, about 199 s are there. Load 1 was fast because loops are written faster, so expect more. Training texts are last and fall out first.

## 4. Split: PASS
- 53 texts, 26 novels by 26 authors, 8 papers. No book, author or paper in two parts. Parts and sources of the old texts unchanged. Prompt checksums and lengths right, no prompt twice, start word in all 44 new ones.
- 8 equal words in a row, task sentences left out: none between texts of different parts or different sources, none with the 16 old recordings (words read by the model; for load 1 also the written ones).
- Scoreboard: no hit with p-trial, p-anne, p-immensee, **q-trial, p1q, pnq**, p1m, pn1m, nv12k, nor with clrace3's newer candidates (c1 to c3, u1, u2, nvq, nvc). Of the 1M texts the first 30,000 and last 60,000 words were compared; between them the front page repeats.
- Halves 16 and 15; no source in both (paper4 and paper4b are in the same half).

## 5. fit.py and the pass rules: PASS, with P2-1, P3-1, P3-2
- test_fit (own copy): all pass. It refuses the 7 looped recordings of load 1, every text marked train or settings, a text twice, a missing novel, two other missing texts; it accepts the 16 old recordings and the 9 good ones of load 1.
- TESTED by me: 10,999 words refused, 11,000 accepted; a half with 9 texts refused, 10 accepted; `unseen` refused for fitting; novel14 (looped, no longer listed) refused as unmarked.
- The three rules in the code are those of section 3 (10 % and lower end above 0; above the mean of the halves; not below -1.0 %). Numbers and texts are fixed by checksum; no fit exists.
- An unseen novel that loops again is replaced only by the coordinator, by the next passage of the same book (section 12). Recording the same text again would give the same loop.

Not tested: anything on the cards; the live-step part of `fit.py align`.
Scripts and logs: /srv/dev-bulk/builds/ds41-iq1m-clctx/recaudit2 (overlap2.py, cut.cpp, cut.py, one.sh, mut1.log, mut2.log, dry.sh, fc/own.py).

VERDICT: PASS
