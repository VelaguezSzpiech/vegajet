# Would a better draft model pay? (26 Dec, CPU and logs only)
**Short answer: no option is likely to reach +10 % at 1M on prose.** That takes about 35 of 100 wrong draft words made right. Training on our model's answers is the only one that could, my estimate for it is +2 to +6 %. Recommendation: no training now; first two checks that need no cards.

Terms: *words per step* = words written per run of the main model. *Place 1 to 5* = first to fifth drafted word. Scripts and logs: `draftstudy/`.

## 1. What runs today
- **Origin:** DeepSeek's own draft model, the three `mtp` layers of the 1214 release. The pack names that release as its only source. We have trained nothing in it. It was made for DeepSeek's original weights, not for our IQ1_S (INFERENCE: it ships with them; there is no training note).
- **Ours are only the wrapping:** 3-bit experts, 4-bit for part of the dense matrices, norms and heads unchanged (`ds41-1214-dspark-q3`). body_v9 and head_v12 are kernels, the bias tables a precomputed short list. None of them is a trained change.
- **Loss by our quantisation** (CPU, 96 places per text, MEASURED), words per step: prose 2.62 to 2.56, thinking text 2.73 to 2.63, code 4.74 to 4.73.
- **On the cards** it may be a little more: 98 equal places on four prose texts give 1.31 right words against 1.45 on the CPU with original weights (-0.14 +- 0.11, not proven).

## 2. The earlier training (20 Dec, vj-ds41-swarm)
- **Target:** another version of the main model (GIGA) with 44 of 128 draft experts. So its draft file was fitted to another model.
- **Small run (W26):** 16 texts, 1,732 words, 30 training steps on norms and a few matrices (767,248 numbers). A draft file exists. Its words per step on unseen text were never measured.
- **Large run (kd117k):** 337 texts, 117,400 words, only 1,123 usable training places. **It never got as far as training.** The 17 GB are half-finished recordings: the second pass stands at layer 31 of 40, without the final word chances.
- **Before / after:** no number exists. The reports say so themselves.
- **Why not in use:** never finished, never tested, and the main model was changed. For IQ1_S the recordings are of no use, because they hold the other model's states. The method and the test split can be reused.

## 3. Where prose is lost
Share right at place 1 to 5, if all before were right:

| text | words per step | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| code answers, CPU | 4.32 | 0.92 | 0.90 | 0.90 | 0.87 | 0.86 |
| prose answers, CPU | 2.44 | 0.68 | 0.62 | 0.60 | 0.59 | 0.57 |
| prose1 / prose2 on the cards, all five checked | 2.50 / 1.86 | 0.69 / 0.56 | 0.63 / 0.35 | 0.45 / 0.33 | 0.60 / 0.74 | 0.61 / 0.00 |

(Places 4 and 5 on the cards: only 17 to 52 cases.)

For novels and 1M the logs only show words the rule offered, so shares per place would look too good. What can be said is how often word 1 was offered AND right, as a share of all steps: p-trial 72 %, p-anne 31 %, p-immensee 26 %, 1M 51 and 44 %.

**The 1M "prose" is three scientific papers, not a novel.** The two weaker novels are much worse, so +x % at 1M does not carry over to stories.

How sure is our own model (CPU, its real word chances)?
- Prose answers: it gives its best word over 90 % in 72 % of places, and there the draft is still wrong in 20 %. **46 % of all first-word misses are such sure places.** This is what training could repair.
- Thinking text: only 20 % of the misses are at sure places. The rest are real coin tosses between words.
- A wrong draft word is the model's second choice in 37 % and its third in 21 % of cases (prose answers).
- Offering the draft's own second word too: 2.44 to 2.53 words per step (older simulation, already dropped).

## 4. What each gain is worth at 1M
SIMULATED: real rule code, 8 recorded prose texts, measured step times of the whole stack at 1M (basis 84.5 tok/s; measured on the cards 90.5 and 85.6).

| wrong draft words made right | 0 % | 10 % | 20 % | 30 % | 50 % |
|---|---|---|---|---|---|
| words per step | 1.91 | 1.98 | 2.08 | 2.21 | 2.48 |
| tok/s | 84.5 | 85.9 (+1.7 %) | 88.4 (+4.7 %) | 91.4 (+8.1 %) | 97.3 (+15.1 %) |

| option | forecast at 1M, prose | needs | risk | smallest test that can refute it |
|---|---|---|---|---|
| **(a) train on answers of our IQ1_S** | ESTIMATE: 10 to 25 % of wrong words, 2.0 to 2.15 words per step, 86 to 90 tok/s, **+2 to +6 %** | ESTIMATE: 300,000 words written by our model, about 1.2 h on three cards plus loads; 9.5 GB; then about 4 h on one card. The experts stay fixed (13.6 billion numbers do not fit for training) | gain on prose bought with a loss on code; new file format for the changed parts; a different kind of text gains nothing | 20,000 words (one load, about 5 min of writing, 0.6 GB), fit the small parts only, test on unseen texts. Under 10 % of wrong words repaired, or no growth from half to all data: stop |
| **(b) small correction of the head** | MEASURED on the CPU, 16 texts, tested on texts left out: 2.545 to 2.547 right words + 1 on prose, code 4.260 to 4.265. A larger one (rank 8) learned its texts by heart: 3.40 to 4.09 there, 2.545 to 2.456 on unseen prose. **About 0 %** | nothing new | 16 texts are few: more data could still help, that is then (a) | done: no gain |
| **(c) copy from the context** | ESTIMATE: +0 to +3 % on papers, about 0 on novels | no training, no card memory; the code exists (off) | wrong copies cost 4 to 7 ms per row | count repeats in 1M words of real long books, CPU, minutes. Under 15 % of places with six equal words: stop |
| **(d) cheaper draft step** | SIMULATED: 0.55 ms less +2.2 %, 1.0 ms +4.4 %. Even a free draft gives only +10.1 % | seven kernel rebuilds for 0.55 ms (DEAD_ENDS) | much work, none above 0.21 ms | already closed |

On (c), MEASURED on real text: six equal words stood before in 5.6 % of places in the 12,000 words of papers, and 2.3 following words were right. In the novels (1,200 words) 0 to 0.3 %. With more context it grows slowly (3.9 % with 1,000 words, 6.8 % with 10,800).

**Disk:** /srv/dev-bulk has 38 GB free, under the 40 GB limit. The large recording of (a) needs space freed first.

## 5. Plainly
- **None of (a) to (d) is likely to reach +10 % at 1M on prose.** (a), (c) and (d) together might come near it (ESTIMATE +4 to +11 %); they overlap, so the sum is not certain.
- I would not start training now. First, on the CPU: (1) the repeat count for (c); (2) a repeat of the card-against-CPU comparison on more places, because a real loss there would be ours to repair without training (ESTIMATE +2 to +3 %).
- If the user wants training anyway: only the 20,000-word test of (a), with its stop rule fixed beforehand.
