# Round 12 — `97d6290`

**No new P0 established in normal local use. Two card tests have reproducible blockers, and several checkers still accept wrong answers.**

## Ranked findings

### P1-1 — SIGTERM can still leave the engine blocked

**High confidence; reproduced.**

`tools/m5n/vj_m5n_engine.cpp:2411–2429,2911–2915`; `tools/m5n/m5n_serve.hpp:28–35`; `stop_card.py:12–21`

I ran a copy of `stop_card.py` against the extracted engine input loop and signal handler with mocked HSA release.

- Loading and idle: exit 143.
- Stalled reader: **still running after 20 seconds**.

`strace` confirms that SIGTERM interrupts the blocked `write()` with `EINTR`. The engine then processes another buffered malformed line and blocks on its next error response before checking `stop_signal`. Closing the reader allows exit 143.

The card test will consequently reach `p.kill()` without ordered release. Fix this before running it.

### P1-2 — The variant test still ends on lane zero

**High confidence; reproduced with the actual scheduler.**

`promptcache/work/lanes_v.jsonl:3`; `block3.sh:14–22`; `tools/m5n/m5n_lane_sched.hpp:73–123`

| Request | Last decode step | Lane |
|---|---:|---:|
| `short33/1` | 399 | 2 |
| `short33/0` | 429 | 0 |

The copied variant checker rejects these otherwise correct results. Changing the simulated long request from 400 to 440 tokens puts its final step on lane 2.

### P1-3 — Wrong answers can escape the raw reference checks

**High confidence; reproduced with fabricated logs and responses.**

| Location | Accepted incorrect input |
|---|---|
| `serve_card.py:21–27,54–57`; `ref.py:6–26` | Two burst responses replaced with unknown IDs and wrong tokens. Both checks passed; only 33 of 35 answers reached the reference. |
| `chk.sh:13–17`; `block3.sh:10–13,24` | Tight-cache run with zero hits and all 28 answers wrong. The ordinary run overwrites its reference input. |
| `chk.sh:21–30` | Incorrect duplicate lane responses followed by correct responses. Dictionary replacement hides the incorrect ones. |

Ordinary wrong or truncated responses with the expected IDs **were rejected by `ref.py`**. Cold-lane cache hits and nonzero lane exit codes were also rejected.

### P1-4 — Prefill qualification remains incomplete

**High confidence; reproduced.**

`batch2/work/pre.py:21–41`; `pre.sh:6`; `block3.sh:29–31`

With correctly sized, identical synthetic final-state files, the checker returned success for:

- All 30 timed answers truncated to one token.
- 30 copies of a single result.
- An incorrect `bits/0/gemm` token.
- Only 25 of 30 real timed requests.

A changed token in one ordinary timed result was correctly rejected.

The real wrapper still accepts timeout 124. I reproduced GNU `timeout` returning **124 even when the mocked engine exited 4 for failed release**.

### P1-5 — Shutdown and output failures are still masked

**High confidence; reproduced.**

`tools/m5n/nano.py:72–75,124,217–222`; `tools/m5n/vj_m5n_engine.cpp:2571,3118,3139–3140`

- On requested shutdown, mocked child exit 4 produced Python exit **0**, both before and after READY.
- The batch-output pattern returned **0** with `ferror(stdout)=1` and `ENOSPC` on `/dev/full`.

Unexpected child termination after READY is now reported correctly.

## 1. Audit 11 disposition

| Previous finding | Status |
|---|---|
| P1-1 Card tests certify incorrect answers | **Partly closed** |
| P1-2 Prefill qualification incompatible/incomplete | **Partly closed** — switches fixed; checker incomplete |
| P1-3 Shutdown and failure reporting | **Partly closed** |
| P1-4 Long-running service bounds | **Closed for the accepted local-use scope** |

**Verdict 1: FAIL.** The current card suite cannot complete reliably or establish the full exact-token contract.

## 2. Diff review

**Prefill products: STATIC AND CPU PASS.**

- `ops/kernels/m5n/vj_m5n_gemm_q8.hip:56–77,184–245,435–558`: integer dot accumulation and floating-point order preserved. Router FMAs retain column order `1,0,3,2`, confirmed in compiled ISA.
- `tools/m5n/vj_m5n_engine.cpp:526–527,801–836,1707–1719`: Split-K scratch bound preserved, reduction barriers intact, router allocation sufficient. No LDS alignment, tail, bounds or divergent-barrier defect found.
- Both switches default off. All 32 previous `.co` files are byte-identical to c5.
- Both CPU emulators passed all 14 cases; **50,153 output floats matched byte-for-byte**.
- All 33 code objects passed the rebuilt metadata and ISA gates. New kernels: 5,632/5,632/6,912 bytes LDS, maximum 48 VGPR, zero spills.

**Signals: PARTIAL FAIL.** No new ordinary inference-time EINTR failure established. Input polling and reads tolerate interruption. The interrupted output failure above is reproducible. `core/gguf_reader.cpp:31–32` also does not retry `pread()` on EINTR, although I did not establish a normal local-file failure.

**Exit code 4: ENGINE PASS, WRAPPERS FAIL.** `vj_m5n_engine.cpp:2797–2802` correctly overrides both normal return and exit 143 with 4 on mocked release failure.

**Verdict 2: PARTIAL PASS.** Kernel changes pass offline review; shutdown and failure propagation remain incomplete. No GPU or model execution performed.

LOCAL USE: FAIL
