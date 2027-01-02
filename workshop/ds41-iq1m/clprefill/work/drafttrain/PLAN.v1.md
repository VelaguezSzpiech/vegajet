# 20,000-word test: does the draft model get better on answers of our IQ1_S? (written 26 Dec 2026, before any recording or fit)
Order of the coordinator, 26 Dec: the test only. No full training, no trained draft as default, main model and the pack /srv/ai/work/ds41-1214-dspark-q3 untouched.

## 1. Texts, split by whole texts (fixed)
44 texts of 480 written words = 21,120. Our IQ1_S writes on from a real beginning of 256 to 384 words (novel, paper) or answers a question.
| kind | training | unseen |
|---|---|---|
| novels, one place per book, every author in one part only | 13 | 7 |
| papers | 5 | 3 |
| answers in prose | 4 | 2 |
| code | 4 | 2 |
| chat | 2 | 2 |
| sum | 28 | 16 |
Also unseen: the 16 older recordings of our IQ1_S (8 prose, 8 code; iq1s/work/caps).
Never in training: The Trial, Anne of Green Gables, Immensee, Pride and Prejudice, the papers dloop, slimspec and evict (the tail p1m), and nothing else by these authors.
Which book goes where is drawn by a script with a fixed seed before the recording and stored with checksums (texts.json).
A text that ends early keeps its words. A text that repeats itself (more than a third of its 8-word groups twice) is left out on both sides, named, not replaced.

## 2. Measure
At every written word with five following ones: five draft words, the words before them taken as right. The truth is what IQ1_S wrote.
- **Repaired share** = 1 - wrong draft words after / wrong draft words before, places 1 to 5 together, per text, then the mean over texts.
- **Words per step** = 1 + right words in a row, per text, then the mean over texts.
- Before = today's pack rounding (3-bit experts, 4-bit matrices, 4- and 8-bit inputs, `k3` in draft/score_q.py). After = the changed parts rounded into the SAME formats. Float results are told, they decide nothing.
- Uncertainty: 90 % range from 10,000 draws of whole texts.
Settings (rank, step size, decay, number of rounds) are chosen on 4 of the 28 training texts. The unseen texts are looked at once, at the end.

## 3. Stop rule
Passed only if all three hold on the unseen texts, after rounding:
1. repaired share on unseen prose (novels, papers, answers) at least 10 %, and the lower end of its range above 0;
2. all training texts repair more than half of them: mean of two different halves, difference above 0;
3. words per step on unseen code (2 new, 8 old) not more than 1 % lower.
Anything else = stop. No second recording and no new rule for the same data. A pass is no order to train further: that needs the user.

## 4. Recording
- New switch in the program, off by default. It writes the rows (3 x 5,120 numbers) at the moment they are handed to the draft model, so they are the live rows by construction; also the 128 rows before the first written word.
- Per written word: the words, the 64 best words of IQ1_S with their values and the sum over all, so that the fit can learn chances and not only the best word.
- Size: rows as 16-bit numbers after division by 8 (the largest is 196,000, too large for 16 bits otherwise) = 30.7 KB, chances 0.5 KB. 21,120 written + 5,632 before = 0.84 GB, limit 1 GB.
- Check on the CPU: a stand-in device writes known rows, reader against the draft's own copy bit by bit; in the run a checksum of the full rows of every commit, and the 16-bit loss measured on the older recordings.
- Loads: 2 of at most 300 s. A load takes 92 s until the first word, about 190 s remain; 10,560 words at 12 to 14 ms = 127 to 148 s, reading 22 beginnings about 45 s (ESTIMATE). What does not fit is left out and named; one more load only by order of the coordinator.

## 5. What is fitted
- Experts, gate, word tables and head stay fixed.
- (a) all small vectors (norms, stream mixing, sink), (b) a low-rank change (4 or 16) of main_proj, wq_a, wq_b, wkv, wo_a, wo_b and the shared expert. About 1 to 5 million numbers.
- On the cards the low-rank part is added INTO the matrix and rounded into its present format. Same sizes, same kernels, no slower draft step. A change that would need a second product is not allowed.
- Rounding is in the loop while fitting (forward rounded, step through it).
- Loss: half the chances of IQ1_S, half its word.

## 6. Where it runs
| | time | memory |
|---|---|---|
| CPU, 9 cores | about 11 min a round, 30 min a fit; about 10 fits = 5 h (ESTIMATE) | under 8 GB |
| one MI50 | about 1 to 2 min a round; about 10 fits in 10 to 15 pieces of at most 300 s (ESTIMATE) | about 20 GB of 32 |
The script is the same for both. The CPU comes first: gradients against small differences, start value equal to draft/score_q.py. Whether torch works on the MI50 through gpuq is NOT KNOWN yet. The card is used only if it saves hours.

## 7. What this can bring (from DRAFT-STUDY.md, SIMULATED)
At 1M, prose, basis 84.5 tok/s: 10 % repaired = 85.9, 20 % = 88.4, 30 % = 91.4, 50 % = 97.3. **So 100 tok/s is not reachable with this alone, even with half of all wrong words repaired.** The recording is made at short context; whether the gain holds at 1M is a separate question.
