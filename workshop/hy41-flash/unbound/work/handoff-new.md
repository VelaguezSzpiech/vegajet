# Hy4.1 Flash engine: session of 2026-12-27, uncensored build. Parked again, do not resume unasked

**`current/unbound`** (/srv/dev-bulk/builds/hy41/merged/v1-unbound, RUN.txt there) stands beside `current/merged`, which is unchanged. It is the same stock IQ3_S file with 339 Q8_0 tensors of nokeepai Unbound v1.0 (3 GiB) laid over it while loading; same card memory. Sources: unbound/src (local git), engine branch hy41/unbound-i8 (mode 32), hy41/unbound-pace (pauses). Nothing pushed, nothing deleted.
@@DECISION@@

MEASURED, uncensored weights, one run each unless noted. The weights write other texts than stock, so draft speeds are not like for like. Stock = older figures of `current/merged`, not repeated on 12-27.
| | Stock `current/merged` | Uncensored, mode 26 | Uncensored, mode 32 |
|---|---|---|---|
| Plain decode, tok/s | 148.8 | 144.4 to 147.3 (five texts) | same decode path |
| Drafts code / en / de | 217.8 / 195.0 / 177.2 | 203.5 / 190.0 / 176.7 | 203.3 / 188.8 / 176.9 |
| Drafts tool / copy-edit | 207.3 / 278.9 | 219.8 / 261.6 | 219.9 / 261.7 |
| Reading 1,000 / 1,900 tokens | 392 / 420 | 394 / 421 | 420 / 454 |
| Peak memory / junction C | 65 / - | 68 / 78 | 67 / 77 |

- Exactness: on all five texts drafted words and best logits equal plain decoding (plain1 against i8ref and i8a); drafts equal plain from the same caches after all three fast-read prompts in each mode.
- Harmless-text KLD against stock 0.051 mean, best word 440 of 480 (owner approved 12-27). Three sensitive prompts in both modes: coherent, no refusal.
- RAS counters unchanged after every run where checked, ue/ce/de 0 on all cards.
- 1M context (run m1): older `core` engine only, no drafts, 30.23 / 30.16 / 30.14 GiB; token to token 18.2 ms at 200k (55 tok/s), 33.5 ms at 1M (29.8 tok/s); 53 C memory, 59 C junction. Caches were filled with repeated text: fit and speed, NOT answer quality.
- `current/merged` and drafts still stop at 2,048 tokens; the batched path beyond stays unverified, not touched.

**Fact check at 7,630 tokens: NO RESULT.** u-needle: 72 C memory stop at position 1774. needle2 with pauses: 180 s cap at 7530. needle3 (shorter pauses, HY41_PACE=250:1100): start-up fault of card 0 before any kernel (rule 9). Lane unbound is blocked by unbound/work/NO-CARDS and faultguard; **`hy41-unbound.sh` uses this lane, so `current/unbound` cannot start until both are lifted** by the coordinator or owner. Then: `run.sh needle4 needle`; expected answers TANGERINE-4417 and Ilse Vandermeer.

Decisions of the owner 12-27: draft confidence 0.80 (sweep 0.80 to 0.40: geometric mean 208.2, 207.7, 205.3, 203.7, 202.8). T4 INT8 sums over the cards: not built (CPU: ar8 0.00210/98.44 %, ar16 0.00180/98.70 % fail; ar8e 0.00139/99.22 % passes by one position; layer 0 not covered). Step 5 kernel surgery: skipped, no clean lossless win of 300 us found.
INT8 reading (mode 32), CPU gate on short texts: KLD 0.00119, best word 99.74 %. Its first word after the 1,900-token prompt differs from mode 26 (top scores 16.38 and 16.22).

