# Plan: 200 tok/s on DeepSeek V4.1 Flash 1214 IQ1_S, three MI50, all experts

Written 2026-12-23. Replaces the IQ1_M version (kept as PLAN-200-M.md). Every number is marked MEASURED, DERIVED (calculated from measured data) or ESTIMATE.

## 1. Goal and pass test
- **200 tok/s average on code and maths**, greedy, one chat, normal chat length, DSpark drafts (owner decision 2026-12-24, was DFly2).
- Without drafts: 70 to 80 tokens per second (user, 2026-12-24), that is 12.5 to 14.3 ms for one row.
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
| On IQ1_S | unknown | gate G1 |

Time for one step with 6 tokens. About 314 of 384 experts per layer on the cards (82 %), 40 of those places as a cache, draft model as delivered, cards filled to 31.5 GiB each (owner decision 2026-12-23, was 30.2).

| Part | Code | Prose | Label |
|---|---|---|---|
| Reading weights on the cards | ~6.2 ms | ~6.2 ms | DERIVED from the IQ1_M model, scaled to IQ1_S sizes |
| Waiting for RAM | ~1.8 ms | ~2.7 ms | DERIVED, routes recorded on IQ1_M |
| Draft model | 5.4 ms | 5.4 ms | MEASURED on the same cards, other engine |

| For 200 tok/s | Step may take | Left for everything else | Per layer |
|---|---|---|---|
| at 4.7 tokens (code) | 23.5 ms | 10.1 ms | 250 us |
| at 4.1 tokens (average) | 20.5 ms | 7.1 ms | 180 us |

On IQ1_M that part is about 410 us per layer for ONE token today (DERIVED, 46 tok/s). It must fall to 180-250 us for SIX. This stays the hard part.

Why S instead of M: experts are 91.0 GiB instead of 107.0. M would leave 138 us per layer on code at the same card limit. Published score 98.9 % of the original against 100.2 %.

## 3. What we already have
- Best kernel set hs50 with its switches: 21.71 ms, one run; the 6,396-token quality run is outstanding.
- Batched prefill on the cards: checked bit for bit on 129 tokens, all logits, up to 64 rows. With 6 rows it is nearly the check step we need. 18.8 ms per token today.
- `RamRollback`: undo for rejected drafts, host side only. `draft_context`: hands the draft model its inputs.
- For DSpark: reference `dspark_ref.py`, original weights (shards 44 to 46 of 1214) and the 8.5 GB GGUF; scorer `draft/score.py`. For DFly2 (no longer planned): kernels (`vj_dfly2_*.hip`) and a CPU reference with an acceptance scorer (w11_dfly2).
- All of this was built and tested with IQ1_M. Everything except the experts has the same format in S (0 other tensors differ).
- **New in S: the 1-bit format Q1_0** (1.125 bits per weight, derived from file sizes). 52 of 120 expert tensors use it and we have no kernel or loader for it. The other four formats are covered.
- Missing besides that: 6-row decode on the cards (`forward_batch` refuses the card index), undo on the cards, draft loop, chat server.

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
### Phase 0: S runs correctly
- Get the five S files (103.84 GB), check sha256 against the published hashes.
- Q1_0: loader, CPU reference checked against ggml, then expert kernels for 1 and 6 rows. One bit per weight needs no lookup table, so it may be faster than IQ1_S-type kernels (ESTIMATE; Iron Rule and probe decide).
- Expert sizes now differ a lot between layers: plan places by bytes, not by a fixed number per layer.
- Record routes on S and rebuild the placement. The M placement is only a start.
- First correct token against the CPU reference, then plain speed and next-token loss on the 6,396 tokens, next to M.

### Phase 1: two measurements that can stop the plan, then memory
- **G1, draft hits. DONE 2026-12-24, passed (limit was 4.3 on code).** Tokens per step of 6, S's own greedy answers to 16 prompts, CPU references: DSpark code 4.74, prose 2.62, thinking 2.73; DFly2 4.35, 2.38, 2.18.
  - Code at 200 tok/s therefore needs 23.7 ms per step, draft included. Prose and thinking cannot reach 200; choose the draft depth per step.
- **G2, cost of checking 6.** Existing prefill path with 6 rows, MRI on. Can run on M today, before S is ready. Above 60 ms: expect 100, not 200, until phase 2 proves otherwise.
- Expert cache: 40 places per layer for recently used experts. On M's routes it cut RAM waits by about 40 % on code and by more than half on prose (DERIVED). Repeat with `ram-replay` on S.
- Prefetch only if G3 misses by less than the remaining wait. With S it can win about 2 ms on code at most.
- **Fill the cards to 31.5 GiB each.** Raise `limit` in `core/offload/ram_engine.hpp`; the start-up check must still refuse anything above it. About 0.48 GiB per card stays free for the driver.
  - Go up in steps: 30.2, 30.8, 31.2, 31.5. Each step: start, 2,000 tokens, `evicted_ms=0`, clean shutdown. Then 30 minutes of continuous load at 31.5.
  - Any eviction or failed allocation: back to the last clean step. 30.2 gives about 298 places and costs roughly 1 ms per step on code.

### Phase 2: check 6 tokens in 18 ms (decides everything)
All lanes work on the 6-row step only; work on one-token speed stops. Targets per layer for all 6 rows, on the slowest card:

| Lane | Part | Target |
|---|---|---|
| experts | gate, up, down: all rows of an expert in one launch, each expert read once | reads + 40 us |
| attn | attention, q, output, shared expert, 6 rows per launch | 50 us |
| flow | HC, router, posts: all rows in one submission; CPU only reads the route | 40 us |
| prefill | whole step, index for 6 rows, card-side undo | 20 us |

- Order: always the largest block in the latest MRI. Two failed variants of a kernel: X-Ray before a third.
- **G3:** 6-row check at 18 ms or less with waits: go on. 18 to 30 ms: 200 is off, continue to 120-165. Above 30 ms: stop and report.

### Phase 3: draft loop
- DSpark on the cards, equal to the CPU reference; its time there is NOT measured yet (5.4 ms above is DFly2 on another engine); then draft, check, accept, undo.
- Undo must pass every accepted length 0-6 at the edges: 128-token window, 512 picks, odd positions, end of context.
- Draft depth chosen per step from the draft model's own confidence. Plain decode whenever that is faster, so drafts never slow a text down.
- **G4:** same tokens as without drafts on 6,396 tokens; every difference explained as a rounding tie or fixed.

### Phase 4: finish
- Full quality run, hidden-fact tests at 8k and 128k (1M as far as heat and time allow), 30 minutes of continuous load at 31.5 GiB, `evicted_ms=0`, no swap.
- Chat server, then the pass test of section 1. Publish only after that.

## 6. How it runs in one go
- Phases run without questions. Gates G1-G4 are the only stop points; each writes its result here.
- Q1_0 work, the draft kernels of phase 3 and the undo tests start in parallel with phase 2; none needs the cards at first.
- One coordinator owns the cards. Every change: Iron Rule, object proof, probe, one trial, MRI, keep or drop, one line in COMMON.md.

## 7. Risks
1. Six tokens in 180-250 us per layer beyond the reads may not be possible. The largest expert kernel did not move in five trials.
2. DSpark was measured on 16 own prompts only; other text can give fewer hits.
3. RAM copies were measured with idle kernels; under load they may be slower.
4. At 31.5 GiB only about 0.48 GiB per card is free; an unexpected allocation can stop the engine.
5. Q1_0 is new work, and routes on S may differ from the M recordings used here.
6. Heat: a card reached its limit after about 100 s at full speed. Long answers may run slower than the 512-token test.

## 8. Fallback
IQ1_M with drafts, PLAN-200-M.md. It keeps the better published score but waits longer for RAM.

## 9. Owner decisions before start
1. Download of S and where it goes. `/srv/ai/work` has 56 GiB free, S needs 97. `$MNT/ai-active` has 125 GiB free.
2. Which agents run the lanes: Astra was out of quota at 20:15; Neon was planned as the replacement.
