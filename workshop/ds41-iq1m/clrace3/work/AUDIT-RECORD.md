# Audit: recording for the draft training test (21469dd9, drafttrain/rec.sh, PLAN.md)

26 Dec 2026, clrace3, CPU only. Nothing changed in clprefill's folders. PLAN.md changed during the audit (section 9 added, 18:36); judged is the version 9fa961df with fit.py of 18:36.

**Short:** the recorder is right and may stay as built. Two points in the rules must be repaired before anything is recorded: P2-1 (names) and P2-2 (which texts count for rule 1). Both are text or file names; no new build is needed.

## Findings
**P2-1. Six old and six new texts have the same names.** texts.json has code1 to code6; the old unseen recordings in iq1s/work/caps are also code1 to code6.
- fit.py, Text(name), takes the new .drec first. After the recording, "judge ... code1 code2 ..." therefore reads the new texts: code1 (settings) and code2 to code4 (training) would count as unseen code. Six of the eight old code texts can no longer be reached.
- So rule 3 (2 new + 8 old code texts) cannot be computed, and would look better than it is, without any message.
- base_of() also keeps its result by name only: a base made from an old recording is reused for the new text of the same name. Today base/ holds code1t, prose1, prose2t, so nothing is wrong yet.
- Repair: other names for the new code texts before the recording (texts.json, prompts.txt, checksums, rec.sh --cpu again), and judge should refuse a text whose part is not "unseen".

**P2-2. Rule 1 does not say which texts count.** Section 2 counts the 8 old prose recordings as unseen; rule 1 says "unseen prose (novels, papers, answers)"; rule 3 names its old texts, rule 1 does not. That is 12 or 20 texts, and fit.py prints "prose, all" for whatever names it is given. The choice could be made after seeing the numbers. Fix in one sentence before the recording. In the same place:
- rule 2: on which texts (unseen prose or all unseen) "more than half of them" is measured. The halves themselves are fixed since section 9;
- rule 3: mean over texts of the change per text (fit.py's "by text") or change of the means;
- how many unseen texts may be missing (no time, repeats) before a rule counts as not decided.

**P3-1. Time is tight.** About 192 s remain after loading (92 s). ESTIMATE per text 8 to 10 s (rest 0 to 3.5, reading 1.2, rest 0.5 to 1, writing 4 to 6 s, chances on top): 19 to 22 of 22 texts. Training novels are last and drop out first.
**P3-2. One text without time ends the program with an error.** card.sh then counts a failed run, and the second load needs `card.sh explain` first. The saved texts are good. The same load cannot be repeated as it stands: existing files are refused, and rec.sh insists on all 22 names.
**P3-3. Pauses for heat have no end time in this mode** (Reader::until is not set). A pause that begins just before 284 s can last up to 20 s and run into the limit of 300 s. Only the text in work would be lost.
**P3-4. PLAN.md contradicts itself:** sections 1 and 4 say 480 words, beginnings of 256 to 384 words and 0.84 GB, section 8a says 736 to 864 words. Valid is 8e (448, 192, 0.77 GB).
**P3-5. A cheap check after load 1:** score the draft on the recorded rows, once as they are and once moved by one row. The first must be near the accepted words of the log, the second clearly worse. This shows the position on real cards, which no CPU test can.

## 1. Off = same program; on = nothing else touched: PASS
- Build: iq_prefill_decode.o rebuilt from 21469dd9, byte-equal (ac6eb521). It is the only object that differs from the parent build look2 (c1ce0d9b).
- Launch lists against staging 746a6dad: own run, 1 to 6 rows, three contexts, both matrix forms: **36 of 36 byte-identical**.
- Dry runs without the switch, four settings: output equal to staging and to the parent, also with VJ_SPEC_RECORD set but empty.
- On (READ): the only files written are DIR/NAME.drec and .part. No path to model, pack or state files. Refused together with the long, paced, fixed, look, probe and trace switches.
- On, the word is chosen on the host from whole rows instead of on the card. This is the existing exactness path; the launches of the output differ, as intended.
- Space: rec.sh starts only with 41,500 MiB free, a load writes about 0.39 GB, so more than 40 GiB stay (46 GiB free now). A load starts only with at most 520 MiB recorded, so the total stays under 1 GB.
- Full disk (played with a file limit): "cannot write", no .drec, a .part stays; with room again the next try succeeds. Kill in the middle (READ): finished texts are whole, because a file gets its name only after it is closed.
- Heat (READ and old logs): pauses before the text, before hot steps while reading, and before writing. The pause guard above 448 words is untouched. MEASURED earlier: 191 drafted words end at 55 to 58 C junction; reading is what heats (75 C). 447 words without a pause have never been measured; the machine's own guard (82 C) stays.

## 2. Rows, position, following word: PASS
- READ: finish() copies the kept rows into one buffer, gives this buffer to the drafter and then to the recorder; nothing writes to it in between. Rejected rows are never in it. Held-back commits (lazy) are copied from the same buffer.
- test_draft_record built and run by me: all pass, for texts longer than, equal to and shorter than the window, with undone rows and the held-back last commit.
- Alignment: row at position p has the word at p as input and chooses the word at p+1; the draft at place a sees rows a-128 to a-1. fit.py reads it the same way.
- Planted faults, each caught:

| fault | caught by |
|---|---|
| rows one place later inside a step | test, 240 rows differ |
| written rows only, one place earlier | test, 135 rows differ |
| rows from the wrong place of the buffer | program refuses the text |
| position + 1 | program: "rows at 1, expected 0" |
| chances one place later | program: "no chances for the row" |
| chances of a rejected step kept | program: "not the best word of its row" |
| written words moved by one | program: same message |
| start of the window moved by one | test |

- The first two are seen only by the test, not by the running program. The tested code is the code that is built, so this is enough; P3-5 would also show it on the cards.

## 3. The 64 best words: PASS
- READ: the values are the engine's whole output row, taken in the same call in which the greedy choice is made, before anything else. Equal values: the lower word first, as in the choice.
- For every written word the program checks that the best recorded word is the word that was written. The sum over all 129,280 words is stored as its logarithm (left out: words more than 40 below the best, no effect).

## 4. Split: PASS
- 20 novels by 20 authors; the 7 unseen ones (Twain, Cervantes, Dumas, Joyce, Emily Brontë, Chopin, Tolstoy) have no text in training. No author twice, so no second edition. Charlotte Brontë is in training, Emily Brontë unseen: two authors.
- Scoreboard: Kafka, Montgomery, Storm and Austen (tail of pn1m) are not in the set. No 8 equal words in a row with p12k, pn1m's tail or the front text (a manual page); none between any two novels or papers.
- Papers: 8, all CC BY 4.0, no common author among them, none found on the front pages of dloop, slimspec and evict.
- No licence text, header, footer or "Gutenberg" in any beginning. Checksums of texts and prompts agree.
- Unseen questions are other questions than those in training.

## 5. Pass rules: NOT YET
- Fixed by checksum before any recording, with the order of fits, stop after A, choice of the best and one single look at the unseen texts. Good.
- Rule 1: computable, but the set of texts is open (P2-2). Rule 2: computable, halves fixed, set of texts open. Rule 3: not computable as the names stand (P2-1).

Scripts: audit_rec_build.sh; /srv/dev-bulk/builds/ds41-iq1m-clrace3/recaudit (mut.sh, mut2.sh, lists.sh, dry.sh, full.cpp with logs).

Parts 1 to 4 pass, commit 21469dd9 needs no change. After P2-1 and P2-2 are repaired and rec.sh 1 --cpu and 2 --cpu pass again, nothing of this audit stands against the two loads.

VERDICT: FAIL
