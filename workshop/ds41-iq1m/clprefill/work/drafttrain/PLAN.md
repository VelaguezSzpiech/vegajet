# 20,000-word test: does the draft model get better on answers of our IQ1_S? (written 26 Dec 2026, before any recording or fit)
Order of the coordinator, 26 Dec: the test only. No full training, no trained draft as default, main model and the pack /srv/ai/work/ds41-1214-dspark-q3 untouched.

## 1. Texts, split by whole texts (fixed)
**The table and the 192-word beginnings are replaced by section 12 (load 1 ran into loops). The split by books, papers and questions stays.**
44 texts of 448 written words = 19,712. Our IQ1_S writes on from a real beginning of 192 words (novel, paper) or answers a question.
| kind | training | unseen |
|---|---|---|
| novels, one place per book, every author in one part only | 13 | 7 |
| papers | 5 | 3 |
| answers in prose | 4 | 2 |
| code | 4 | 2 |
| chat | 2 | 2 |
| sum | 28 | 16 |
Also unseen: the 16 older recordings of our IQ1_S (iq1s/work/caps): 8 prose (prose1 to prose6, prose1t, prose2t) and 8 code (code1 to code6, code1t, code2t). The new code texts are called newcode1 to newcode6.
Never in training: The Trial, Anne of Green Gables, Immensee, Pride and Prejudice, the papers dloop, slimspec and evict (the tail p1m), and nothing else by these authors.
Which book goes where is drawn by a script with a fixed seed before the recording and stored with checksums (texts.json).
A text that ends early keeps its words. A text that repeats itself above the limits of section 12 is refused, named, and counts as missing.

## 2. Measure
At every written word with five following ones: five draft words, the words before them taken as right. The truth is what IQ1_S wrote.
- **Repaired share** = 1 - wrong draft words after / wrong draft words before, places 1 to 5 together, per text, then the mean over texts.
- **Words per step** = 1 + right words in a row, per text, then the mean over texts.
- Before = today's pack rounding (3-bit experts, 4-bit matrices, 4- and 8-bit inputs, `k3` in draft/score_q.py). After = the changed parts rounded into the SAME formats. Float results are told, they decide nothing.
- Uncertainty: 90 % range from 10,000 draws of whole texts.
Settings (rank, step size, decay, number of rounds) are chosen on the 4 texts marked settings. The unseen texts are looked at once, at the end.

## 3. Stop rule
Passed only if all three hold after rounding. Every text has the same weight, in the mean and in the range.
1. **Unseen prose = these 20 texts: the 12 new ones (7 novels, 3 papers, 2 answers; novels and papers in the form of section 12) and the 8 old prose recordings.** Mean repaired share at least 10 %, and the lower end of its 90 % range above 0. The 12 new texts alone and the 7 novels alone are told beside it, without a rule.
2. On the same 20 texts: mean repaired share of the fit on all training texts minus the mean of the two halves' shares above 0.
3. Unseen code = 10 texts (2 new, 8 old): the change of words per step in percent, first per text, then the mean over the texts, not below -1.0 %.

**Missing texts:** of the unseen texts no novel may be missing, and at most 1 of the others. Otherwise nothing is judged until the missing ones are recorded again (a further load only by the coordinator). fit.py final refuses in that case, and refuses every text that is not marked unseen.
Anything else = stop. No new rule for the same data, and no new recording of texts that are there. A pass is no order to train further: that needs the user.

## 4. Recording
- New switch in the program, off by default. It writes the rows (3 x 5,120 numbers) at the moment they are handed to the draft model, so they are the live rows by construction; also the 128 rows before the first written word.
- Per written word: the words, the 64 best words of IQ1_S with their values and the sum over all, so that the fit can learn chances and not only the best word.
- Size: rows as 16-bit numbers after division by 8 (the largest is 196,000, too large for 16 bits otherwise) = 30.7 KB, chances 0.5 KB. Together about 1 GB, limit 1.2 GB as long as 43 GB stay free (section 12).
- Check on the CPU: a stand-in device writes known rows, reader against the draft's own copy bit by bit; in the run a checksum of the full rows of every commit, and the 16-bit loss measured on the older recordings.
- Loads: sections 12 and 13; each at most 300 s, about 90 s of them until the first word. In each load the unseen texts of the rules come first, training novels late. No text starts unless it can end before 284 s, judged by the longest one so far and at least 12 s. What does not fit is left out and named; one more load only by order of the coordinator.
- After load 1, before load 2: the draft of today is scored on the recorded training texts, once as recorded and once with the rows moved by one. The first must be near the accepted words of the log, the second clearly worse (fit.py align).

## 5. What is fitted
- Experts, gate, word tables and head stay fixed.
- (a) all small vectors (norms, stream mixing, sink), (b) a low-rank change (4 or 16) of main_proj, wq_a, wq_b, wkv, wo_a, wo_b and the shared expert. About 1 to 5 million numbers.
- On the cards the low-rank part is added INTO the matrix and rounded into its present format. Same sizes, same kernels, no slower draft step. A change that would need a second product is not allowed.
- Rounding is in the loop while fitting (forward rounded, step through it).
- Loss: half the chances of IQ1_S, half its word.

## 6. Where it runs
| | time | memory |
|---|---|---|
| CPU, 6 threads | about 16 min a round, 45 min a fit; about 10 fits = 7 to 8 h plus pauses (ESTIMATE) | under 8 GB |
| one MI50 | about 1 to 2 min a round; about 10 fits in 10 to 15 pieces of at most 300 s (ESTIMATE) | about 20 GB of 32 |
The script is the same for both. The CPU comes first: gradients against small differences, start value equal to draft/score_q.py. Whether torch works on the MI50 through gpuq is NOT KNOWN yet. The card is used only if it saves hours.

## 7. What this can bring (from DRAFT-STUDY.md, SIMULATED)
At 1M, prose, basis 84.5 tok/s: 10 % repaired = 85.9, 20 % = 88.4, 30 % = 91.4, 50 % = 97.3. **So 100 tok/s is not reachable with this alone, even with half of all wrong words repaired.** The recording is made at short context; whether the gain holds at 1M is a separate question.

## 8. Additions of the coordinator, 26 Dec, before any recording or fit
Version 1 is PLAN.v1.md. Rules 1 to 3 of section 3 are unchanged.
**a) Short text is not 1M.** All texts here have 469 to 640 words, the goal is 1M. A pass here does NOT show the gain at 1M.
Cheapest later check, only after a pass and only by a new order: one load that records the rows of 192 written words at each of two places of the existing states p1m (real tail on a built state) and pn1m (built state, tail is a novel), 764 words, 24 MB. Old and new draft are then compared on the CPU on these rows, so no trained draft has to run on the cards for it. Two tails give a direction, not a narrow range. Neither tail is looked at before the pass, and neither ever serves for training or for a choice.
**b) Downloads.** Only free texts: novels out of copyright in the USA (Project Gutenberg), papers under CC BY or CC0. Read from the site rules on 26 Dec:
- Project Gutenberg: its web site is for people only; programs use the rsync mirrors. All books come in one rsync connection.
- arXiv: licences from the metadata interface, one request at a time, at least 3 s apart; the papers from export.arxiv.org, 5 s apart.
- Client name "text-fetch", nothing about user or project in a request. Own folder /srv/dev-bulk/datasets/draft-texts, data only, with SOURCES.tsv (source, title, author, licence, checksum). The Gutenberg header and footer are cut off, only the main text is used.
- Slip: before this rule I had asked the Gutenberg web site by script 22 times (first lines of books, 0.4 s apart). Stopped; not repeated.
**c) CPU fit.** nice 19, 6 threads on processors 0 to 5, never 9-11 or 21-23. quiet.py sees a fit started in this folder (TESTED with a dummy) but stands it still for only the first 150 s of a run and not for traces. So the fit also asks gpuq itself before every batch and waits while a run of ours is on the cards.
**d) First stop.** The first fit uses all training texts that are not for choosing settings (31 planned, section 12). Then a report: does it learn at all? If the repaired share on these training texts themselves, after rounding, is not above 0 with the lower end of its 90 % range, the test ends there, and the unseen texts are not looked at.
**e) Sizes as built (26 Dec, before any recording).** 448 words per text instead of 480: above 448 the program demands pauses of 45 s against heat, and that guard stays as it is. 44 x 447 = 19,668 written rows. Beginnings of novels and papers have 192 words instead of 256 to 384, to fit two loads; the draft's window (128) is still full. Questions have 21 to 84 words. Rows 0.76 GB, with chances 0.77 GB.
The 4 texts for settings: answer1, code1, novel1, paper1 (part "settings" in texts.json). Clean paragraphs of a paper can be joined across a figure or formula.
The first written word has no chances (they belong to the last word read); the fit starts behind it. While fitting, chances are compared over a set of words (right words, the best words of IQ1_S and of the draft); every number that is judged uses all 129,280 words.

## 9. List of the fits (order of the coordinator, 26 Dec, before any recording exists; replaces "about 10 fits" in sections 6 and 8c)
"Judged" always means: matrices and norms rounded into the pack's formats. The three pass rules of section 3 stay as they are.
| | fit | texts | rank | step size | rounds | judged on |
|---|---|---|---|---|---|---|
| 1 | A | 31 training | 8 | 0.002 | 3 | the 31 training texts (every 4th place) and the 4 texts for settings |
| 2 | B | 31 training | 8 | 0.0007 | 3 | the 4 texts for settings |
| 3 | C | 31 training | 16 | 0.002 | 5 | the 4 texts for settings |
| 4, 5 | half 0, half 1 | 16 and 15, by whole sources | of the best | of the best | twice as many, so the number of updates is the same and only the amount of text differs | the unseen texts, together with the best |

- **Stop after A** if it does not learn: repaired share on the training texts not above 0 with the lower end of its 90 % range. The unseen texts are then not looked at.
- **The best** of A, B, C is the one with the largest mean repaired share on the 4 texts for settings; within 1 percentage point the earlier one. If the best is not above 0 there, the test also ends, without a look at the unseen texts.
- B and C are left out if the coordinator wants the answer sooner; then A is the best.
- The unseen texts are judged once: best, half 0 and half 1 in one go. The unseen novels are told as a line of their own (BUDGET-100: the weak novel place gains most), beside the rules, without a rule.
- A round = half of the places of every text in random order, 256 places an update, Adam, step size rising over 5 updates and then falling to a tenth. Step size counts in units of the spread of each matrix; for the small vectors in units of their mean size.
- Before the recordings one older recording (prose2t, an unseen text) served for a dry run of 2 updates, for mechanics and time only: nothing was chosen on it and the fit is thrown away.
- The fit stands still during every run on the cards, of any project.

## 11. Noise beside the final numbers (order of the coordinator, 26 Dec; load 1 running, nothing read yet)
The draft reacts to any tiny change of its rows (noise of 0.02 % changes about 100 of 775 words, 0.0001 % still 85). So beside the final numbers stands how much three noise seeds (0.02 % of every number) move the mean repaired share over the 20 prose texts: before and after with the same noisy rows, every 3rd place. For information, to judge a gain near the limit. The three rules stay as they are.

## 10. Repairs after the audit of clrace3 (AUDIT-RECORD.md), 26 Dec, before any recording
The new code texts got names of their own (code1 to code6 were taken by old recordings); which text is in which part did not change. Rule 1 now names its 20 texts, rules 2 and 3 their texts and means, and the number of missing texts is fixed. Sections 1, 4 and 8a now give the valid sizes (448, 192, 0.77 GB). The older versions are PLAN.v1.md to PLAN.v3.md.

## 12. Loops in load 1, new texts (26 Dec, after load 1; no fit has run and no draft score of an unseen text was looked at)
**What happened (MEASURED).** Behind a bare beginning of 192 words our IQ1_S, which always takes its best word, repeats itself: 7 of 8 novel and paper texts of load 1 (share of 8-word pieces that stood before: 0.62 to 0.97). Answers, chats, code and paper4 do not. The 7 are not used for anything. The 16 old recordings pass (largest share in any 64 places 0.06).

The bare beginnings of load 1 also lacked the start word (0) that every scoreboard text has: my mistake, and perhaps a part of the cause (not tested). All new texts have it.

**Which prose.** The goal is free writing at 1M behind a novel or papers. Three things count: the main model must write normally, the kind of prose must be like it, and the rows must be those of a long text. A test of this size can only have the first two.
- **Main part: a task in chat form around a real passage** (300 to 530 words): continue the story, next scene, retell as a letter, essay; for papers referee report, explanation, next section. The recordings without loops are all in chat form, it is how the program is used, and the prose is still that of novels and papers. The draft itself sees only the last 128 rows, so it meets the length of the text only through the rows of the main model.
- **Small part: 2 unseen texts raw behind 1,200 words** (War and Peace, paper7), as on the scoreboard. They may loop again, so they stand on a line of their own and in none of the three rules, and they do not count as missing.
- What this does not show stays section 8a: 1M needs the later check.

**Texts.** Loads 2 to 5 with 11 texts each. In each load first the unseen texts of the rules, then a raw one, then the one for settings, then training.
| | training | settings | unseen, in the rules | unseen, told only |
|---|---|---|---|---|
| novels, chat form | 18 | 1 | 7 | |
| papers, chat form | 4 | 1 | 3 | |
| paper4 (raw, 100 words, ended by itself, no loop) | 1 | | | |
| answers | 3 | 1 | 2 | |
| code | 3 | 1 | 2 | |
| chat | 2 | | | 2 |
| raw | | | | 2 |
| sum | 31 | 4 | 14 | 4 |
From load 1: answer1, 3, 5, chat1, 3, newcode1, 3, 5, paper4. All others are new. Old books and papers: the passage starts where the old beginning started. Six books that were fetched but in no part so far (Middlemarch, Moby Dick, The Call of the Wild, Frankenstein, Treasure Island, The Red Badge of Courage) go to training, their places drawn with a fixed seed (mktexts2.py). No new download. No book or paper is in two parts (checked).
At most 13,500 words for training, 1,800 for settings, 8,000 unseen, 23,300 in all. **Fit A starts only with at least 11,000 clean training words and at least 10 texts in each half**; otherwise the coordinator decides first. Rows at most 1.01 GB with load 1; the limit is 1.2 GB as long as 43 GB stay free (rec.sh checks both).

**Guard in the recorder.** If more than 16 of the last 64 pieces of 8 written words stood before in the written part, the text ends there; kept is what stands before the first repeated piece among them. Fewer than 150 clean words are not kept. It chooses no word. The limit is a quarter and not a tenth, because normal code reaches 0.11 (newcode3) and loops reach 1.00; the limit was set on repeats alone, no draft score was known. fit.py applies the same rule to every text and also refuses more than 10 % repeats over the whole text.
If an unseen novel loops all the same, it is missing (section 3). The same text would loop again, so it is replaced only by order of the coordinator, by the next passage of the same book.

**Fits.** Section 9 with 31 training texts instead of 24, everything else as there: about 80 updates for A and B, 130 for C. The halves have 16 and 15 texts, split by whole books, papers and questions, so that no source is in both. The two raw texts are told beside the rest, no more.
The score of today's draft on an unseen text is also made only inside the final judgement (fit.py final); `fit.py base` refuses these texts. Of three old recordings (prose1, prose2t, code1t) it has been known since the check of the start values: 2.845, 2.490, 3.065 words per step.

**Order.** Load 2, then the align check on its training texts, then loads 3 to 5.

## 13. After load 2 (26 Dec; no fit has run, no unseen text was scored)
Load 2: 10 of 11 texts, none repeats itself, paper2b found no time. A text takes about 19 s, so about 10 fit in a load. Only the order of loads 3 to 5 changes (reorder.py), no text:
- Training papers now stand before the training novels: in the old order each load would have lost its paper.
- The raw texts stand last. They are in no rule and take the most time (1,200 words to read); before the training texts they would have pushed it to about 10,900 words, below the 11,000 that fit A needs. If they find no time, their line stays empty.
- paper2b stands in load 5 behind the settings text.

## 14. After the recordings (26 Dec, before fit A)
**Recorded** (every file checked: size, words read, rows, last row, best words, repeats): 50 of 53 texts of the split. Missing: novel5b and novel9b (training, no time), raw2 (told only, no time). All unseen texts of the rules are there. Training: 29 texts, 12,343 words (counted from the files; fit.py checks it again).
**Align from now on** (fit.py live): in the live steps that kept right draft words, today's draft must find them again in at least 90 %, and at least 20 points less often with rows one place later. The part "as recorded" comes from the base scores. Otherwise no fit starts.
**First report** (order of the user): words per step before and after on training texts (every 4th place) and texts for settings, for novels, papers, answers and code. The unseen novels only after the final judgement.
**Later check at 1M, only after a pass and by a new order** (rec1m.sh, fit.py later; replaces the two places of 8a): 192 written words at each of p1m@1,047,744, p1m@1,047,936, pn1m@1,047,744 and the clean novel place that clrace3's words1mn finds. One load. pn1m@1,047,936 is not used, it is a loop. Told place by place, words per step before and after; no rule and no choice hangs on it. Still weak: four places, and the state behind the novel is a page repeated 51 times with 12,288 words of the novel, no real 1M text.
