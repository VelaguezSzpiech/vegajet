# Round 11 — `1b67963`

**All four previous P0 defects appear closed. Three P1 findings remain partly open.** No new normal-use token corruption or card fault established. Qualification is insufficient for the exact-token contract.

## Ranked findings

### P1-1 — The card tests can certify incorrect answers

**High confidence; reproduced offline.**

- `../serve_card.py:26,36–50`: compares MTP against MTP, not standalone raw greedy. Two error responses compare equal because both lack `ids`. No generation-length or EOS validation.
- `../chk.sh:10–19`: discards the lane engine's exit status. Cold requests reporting cache hits do not fail the checker.
- `../block3.sh:11–17`: compares four lane configurations against each other, not against standalone raw. Its 22 equal-length requests over three lanes leave the final raw request on **lane zero**, missing the original P0-1 failure condition.
- `vj_m5n_engine.cpp:3100–3115,3182`: detected cache differences now fail the process, but zero actual cache hits can still pass.

I ran the actual Python checkers with fabricated responses:

- `serve_card.py`: **PASS** with 22 burst errors, truncated answers and a release report containing `10 errors`.
- `chk.sh` checker: **PASS** with every answer reduced to `[0]` and 352 cached tokens attributed to cold requests.

### P1-2 — Current prefill qualification is incompatible with c5

**High confidence; static and binary-string confirmation.**

`../block3.sh:19–25`; `batch2/work/pre.py:5`; `vj_m5n_engine.cpp:2680–2694`

The current shared `pre.jsonl` requests `pre-gemm` and `pre-router-gemm`. Neither is accepted by c5. Its switches are `pre-router` and `pre-recv`.

Additionally, the wrapper accepts timeout 124 for real prefill, and `pre.py:20–40` does not require the complete request manifest. Grepping for `0 failures` also ignores the checker's exit status.

### P1-3 — Shutdown and failure reporting remain incomplete

**High confidence.**

`vj_m5n_engine.cpp:2458–2476,2618–2619,2955–2958,3159–3162`; `nano.py:119–121,207–216`

- SIGPIPE is now ignored correctly for ordered release. Blocking writes with `SA_RESTART` can still prevent SIGTERM handling indefinitely. Reproduced with libc and a full 65,536-byte pipe: termination completed only after draining it.
- Output errors are not consistently propagated outside interactive input processing.
- With the stand-in engine, child exit **1** resulted in `nano.serve()` returning normally. SIGTERM before READY exited Python while the stand-in child remained alive.
- `m5n_hsa.hpp:416–438`: release failure remains diagnostic rather than part of the engine exit status.

### P1-4 — Long-running service is not fully bounded

**High confidence.**

`vj_m5n_engine.cpp:2493–2518,2529–2531,2624`; `m5n_lane_sched.hpp:29–39`; `m5n_serve.hpp:23–35,59–67`

Prompt storage is reclaimed, but completed `Req` objects, IDs, `todo`, `cached` and step timings accumulate indefinitely. The 64-request limit bounds waiting requests, not lifetime storage.

The eight-request admission limit counts only successful parses. Continuous malformed input or an endless line can still monopolize input processing. The size check also misses an oversized line when its terminating newline arrives in the read that crosses the limit.

`nano.py:122–126,155–165,203–205` bounds active POST handlers, not connection threads.

## 1. Audit 10 disposition

| Finding | Status | Evidence |
|---|---|---|
| P0-1 Draft pointer corruption | **Closed** | `vj_m5n_engine.cpp:765–784,2980–2984`: allocated draft pointers follow lane changes irrespective of `use_mtp`; reset precedes variant change. |
| P0-2 One-token server termination | **Closed** | `m5n_lane_sched.hpp:73–76,112–115,199–202`: CPU scheduler tests passed, including sequential length-one and first-EOS arrivals. |
| P0-3 Python pipe deadlock | **Closed** | `nano.py:73–112`: reproduced both full pipes; first response delivered while second writer remained blocked. Both completed correctly. |
| P0-4 Input truncation | **Closed** | `vj_m5n_engine.cpp:2911–2920`: input equivalence checks and `O_NOFOLLOW`. Concurrent pathname replacement remains theoretical. |
| P1-1 Bad input and service lifetime | **Partly closed** | Oversized-line recovery and both previously invalid ID cases passed CPU tests. Residual growth and starvation above. |
| P1-2 False cache qualification | **Partly closed** | Explicit insufficient memory and detected differences now fail. Checker false positives reproduced. |
| P1-3 Signal shutdown | **Partly closed** | SIGPIPE and cooldown improved; blocked output and Python lifecycle remain. |

**Verdict 1: PARTIAL PASS.**

## 2. Diff review

**Scheduler and prompt ownership: PASS.** No retry spin, lost request, duplicate completion or freed-vector access found on valid input. Idle retries enter blocking input; prompt length is consumed before completion, and background storage owns a copy before reclamation.

**Heat protection: STATIC PASS.** `vj_m5n_engine.cpp:2226–2233,2307,2361,2381,2535,2545–2549`; `m5n_spec_engine.inc:148–150`. Skipping cooldown does not disable the between-step guard. Synthetic heat tests passed, including unreadable sensors. Actual sustained serving temperatures remain unqualified.

CPU scheduler, request, serve, speculation, prompt-cache and heat tests passed. Mocked release passed seven cases. Additional integrated C++ probes were blocked by externally suspended compiler processes; I did not override them.

**Verdict 2: PARTIAL PASS.**

## 3. Card evidence

Independently parsed the three c3 logs and checked their request manifests.

| Log | Results | Generated IDs | Hits | Cached tokens | Drafted / accepted |
|---|---:|---:|---:|---:|---:|
| `chk_small.log` | 28 | 336 | 22 | 58,304 | 1 / 0 |
| `lanes_small.log` | 22 | 880 | 9 | 10,912 | 0 / 0 |
| `chk_real.log` | 14 | 168 | 11 | 29,152 | 98 / 46 |

- **42 state comparisons, 1,517,913,504 bytes, zero reported differences.**
- All 14 small raw/MTP pairs matched. All 11 lane cached/cold pairs matched, including their first 12 tokens against the corresponding single-chat raw results.
- Real 2,581- and 8,000-token prompt results matched the available standalone raw prefill-log prefixes.
- All three release reports show zero errors. Real peak junction reached 82°C with 3,612 ms reported heat pauses.
- All **32 c3/c5 `.co` files are byte-identical**. This does not qualify the changed host integration.

**Still required:** complete per-request standalone raw references; real c5 cache-state checks; nonzero speculative verification and acceptance under lane refill; deliberately nonzero final-lane variant transitions; forced eviction; interrupted background saves; near-capacity contexts; first-token EOS; concurrent pipe pressure; and shutdown during loading, decoding and idle waits.

**Verdict 3: PASS for recorded comparisons only; FAIL for final qualification.**

No GPU access or model execution performed.

LOCAL USE: FAIL
