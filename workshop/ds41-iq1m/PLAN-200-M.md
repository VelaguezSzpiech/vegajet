# Plan: 200 tok/s on DeepSeek V4.1 Flash 1214 IQ1_M, three MI50, all experts

Written 2026-12-23. Every number is marked MEASURED, DERIVED (calculated from measured data) or ESTIMATE.

## 1. Goal and pass test
- **200 tok/s average on code and maths**, greedy, one chat, normal chat length, DFly2 drafts.
- All 15,360 experts, 1M context, same tokens as the engine without drafts.
- Pass: 8 code and 4 maths prompts that were never used for tuning, 512 tokens each, three runs, median, whole-answer time without prompt reading. Report prose and thinking separately.
- Prose will not reach 200: at 2.3 to 3.0 accepted tokens a step may take only 11 to 15 ms, below the floor in section 2.

## 2. The budget
Speed = tokens accepted per step / time per step. A step drafts 5 tokens and checks 6.

| | Tokens per step | Source |
|---|---|---|
| Published average, thinking off | 4.12 | makers, older unquantized V4.1 Flash |
| Published HumanEval | 4.70 | same |
| Published MT-Bench (chat) | 3.03 | same |
| On IQ1_M | unknown | gate G1 |

Time for one step with 6 tokens on code. "Plan" keeps 277 experts per layer on the cards, 40 of those places as a cache.

| Part | Fixed placement | Plan | Label |
|---|---|---|---|
| Reading weights on the cards | 7.3 ms | 7.3 ms | DERIVED, Iron Rule |
| Waiting for RAM | 8.5 ms | 5.3 ms, about 2.7 if half is hidden | DERIVED; hiding is ESTIMATE |
| Draft model | 5.4 ms | 5.4 ms | MEASURED on the same cards, other engine |
| Everything else | - | must fit in what is left | |

| For 200 tok/s | Step may take | Left for everything else | Per layer |
|---|---|---|---|
| at 4.7 tokens, no prefetch | 23.5 ms | 5.5 ms | 138 us |
| at 4.7 tokens, half the wait hidden | 23.5 ms | 8.1 ms | 200 us |
| at 4.1 tokens, half the wait hidden | 20.5 ms | 5.1 ms | 128 us |

Today that part is about 410 us per layer for ONE token (DERIVED from the best run: 21.7 ms, 46 tok/s). It must fall to 130-200 us for SIX. This is the hard part and the main risk.

IQ1_S for comparison, same method, about 328 experts per layer: waiting 1.4 ms instead of 5.3. That leaves 240 us per layer at 4.7 tokens without any prefetch.

## 3. What we already have
- Best kernel set hs50 with its switches: 21.71 ms, one run; the 6,396-token quality run is outstanding.
- Batched prefill on the cards: checked bit for bit on 129 tokens, all logits, up to 64 rows. With 6 rows it is nearly the check step we need. 18.8 ms per token today.
- `RamRollback`: undo for rejected drafts, host side only. `draft_context`: hands the draft model its inputs.
- DFly2 kernels (`vj_dfly2_*.hip`) and a CPU reference with an acceptance scorer (w11_dfly2).
- Missing: 6-row decode on the cards (`forward_batch` refuses the card index), undo on the cards, draft loop, chat server.

## 4. Tools and what each decides
| Tool | Use |
|---|---|
| Iron Rule `ram`, `ram-replay`, `ram-prove` | price every idea before code; no build without a verdict |
| `prove_objects.py`, `ds41_iq1m_card_verify`, probes | correctness of each kernel before the model runs |
| MRI (`VJ_IQ_MRI`, `trial.sh`) | time per kernel and card after every change |
| X-Ray (`vj_xray.py`, `vj_mri_kernel.py`) | why one kernel is slow; needed before a second variant of it |
| `vj_mri_diagnose.py` | first wrong value after a failed run |
| `gpuq` + `guarded.py` | all card runs, heat stop at 82 C / 72 C |

## 5. Work, in order
### Phase 0: two cheap measurements that can stop the plan
- **G1, draft hits.** Finish `draft/cap.cpp` (one missing include), let IQ1_M write 16 answers (code, maths, chat, thinking), score DFly2 with the CPU reference, using the original embedding and head.
  - 4.3 or more on code: go. 3.6 to 4.3: go, but the goal becomes 150. Below 3.6: stop DFly2, score DSpark 1214 the same way.
- **G2, cost of checking 6.** Run the existing prefill path with 6 rows on hs50, MRI on. This gives the first real time per step and its split.
  - Above 60 ms: expect 100, not 200, until phase 2 proves otherwise.

### Phase 1: memory
- Expert cache: of 277 places per layer, 237 fixed and 40 for recently used experts. DERIVED on held-out text, 6 tokens: waiting falls from 8.5 to 5.3 ms on code and from 18.0 to 7.9 ms on prose. Repeat with `ram-replay` on G1's real answers, including the bus time for evictions.
- Room: 277 places need about 31.5 GiB per card (limit today 30.2) AND a draft model near 2 bit. With the draft model as delivered it is about 266 places. Its 2-bit version is suspect (states only 0.74-0.87 similar), so G1 scores both and the faster total wins.
- If 30.2 GiB stays: about 252 places, waiting about 8.6 ms on code, and the RAM pool limit in `ram_load.hpp` must rise from 34 to about 37 GiB. A 38 GiB pool was MEASURED to work with 14.9 GiB of RAM left.
- Prefetch: guess the next layer's experts while the links are idle. Measure first, offline, how often the guess is right. Build only if at least half of the waiting disappears.

### Phase 2: check 6 tokens in 18 ms (decides everything)
All lanes work on the 6-row step only; work on one-token speed stops. Targets per layer for all 6 rows, on the slowest card:

| Lane | Part | Target |
|---|---|---|
| experts | gate, up, down: all rows of an expert in one launch, each expert read once | reads + 40 us |
| attn | attention, q, output, shared expert, 6 rows per launch | 50 us |
| flow | HC, router, posts: all rows in one submission; CPU only reads the route | 40 us |
| prefill | whole step, index for 6 rows, card-side undo | 20 us |

- Order: always the largest block in the latest MRI. Two failed variants of a kernel: X-Ray before a third.
- **G3:** 6-row check at 18 ms or less with waits: go on. 18 to 30 ms: 200 is off on M, continue to 120-165. Above 30 ms: stop and report.

### Phase 3: draft loop
- DFly2 on the cards, equal to the CPU reference; then draft, check, accept, undo.
- Undo must pass every accepted length 0-6 at the edges: 128-token window, 512 picks, odd positions, end of context.
- Draft depth chosen per step from the draft model's own confidence. Plain decode whenever that is faster, so drafts never slow a text down.
- **G4:** same tokens as without drafts on 6,396 tokens; every difference explained as a rounding tie or fixed.

### Phase 4: finish
- Full quality run, hidden-fact tests at 8k and 128k (1M as far as heat and time allow), 30 minutes of continuous load at the new memory limit, `evicted_ms=0`, no swap.
- Chat server, then the pass test of section 1. Publish only after that.

## 6. How it runs in one go
- Phases run without questions. Gates G1-G4 are the only stop points; each writes its result here.
- Phase 1, the draft kernels of phase 3 and the undo tests start in parallel with phase 2; none needs the cards at first.
- One coordinator owns the cards. Every change: Iron Rule, object proof, probe, one trial, MRI, keep or drop, one line in COMMON.md.

## 7. Risks
1. Six tokens in 130-200 us per layer beyond the reads may not be possible. The largest expert kernel did not move in five trials.
2. DFly2 was trained on the older V4.1 Flash; on 1214 in IQ1_M it may guess worse.
3. RAM copies were measured with idle kernels; under load they may be slower.
4. At 31.5 GiB per card, about 0.5 GiB is left for the driver.
5. Heat: a card reached its limit after about 100 s at full speed. Long answers may run slower than the 512-token test.

## 8. Fallback
If G2 or G3 fails because of RAM waits, switch to IQ1_S (104 GB download). It stores experts in formats we already have kernels for. If they fail because of kernel time, IQ1_S does not help.

## 9. Owner decisions before start
1. Raise the card limit from 30.2 to 31.5 GiB (needs the 30-minute load test).
2. Which agents run the lanes: Astra is out of quota as of 20:15; Neon was planned as the replacement.
