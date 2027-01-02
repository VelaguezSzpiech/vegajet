# Round 8 independent audit — `b035998`

**No confirmed P0 for valid configurations.** Two reproducible host-side input defects and incomplete qualification prevent approval.

## Ranked findings

### P1-1 — Unchecked draft depth causes out-of-bounds access

**High confidence; reproduced on CPU.**

`tools/m5n/vj_m5n_engine.cpp:2446,2582–2590`  
`tools/m5n/m5n_lane_sched.hpp:137,187–193,232,238`  
`core/m5n_spec.hpp:46–47,121–129`

The lanes path returns before `AdaptiveK` validates the depth. `--lanes 2 --spec mtp --max-k 4` can index depth 3 of a three-element array.

I reproduced the bounds assertion with the supplied fake backend, two lanes and maximum depth four. Further out-of-bounds writes are possible if that draft proceeds. Actual corruption in the production binary is unverified.

Validate depth before loading. `--min-k` is also silently ignored by the lanes scheduler.

### P1-2 — Empty request file causes invalid access

**High confidence; static.**

`tools/m5n/vj_m5n_engine.cpp:2296,2353,2536–2561`

An empty or whitespace-only JSONL passes validation. Warm-up unconditionally calls `be.prefill(0,0,ms)`, dereferencing nonexistent `reqs[0]` after loading the model.

### P1-3 — Heat protection has coverage gaps

**High confidence in code; actual overheating theoretical.**

`tools/m5n/m5n_heat.hpp:19–29,49–59`  
`tools/m5n/vj_m5n_engine.cpp:579–580,2184–2204,2311–2316`  
`tools/m5n/m5n_spec_engine.inc:148–159`

- Discovery accepts any nonempty subset of cards. A card missed during discovery remains unmonitored.
- Draft-head packing runs without checking the guard. Refill can flush pending MTP work before its first check.
- Single-chat speculation can run three drafts before checking; `--draft-check` can run four individual drafts and their shared launch after one check.

The sampling interval is 100 ms **plus** sensor-read and scheduling delays. There is no demonstrated upper bound on the resulting thermal excursion.

### P1-4 — Test wrappers can return success after failures

**High confidence; checker false positive reproduced.**

`../lanes_synth.sh:5–10`, `../lanes_spec_synth.sh:6–12`  
`../lanes_real.sh:3–4`, `../lanes_spec_real.sh:4–5`  
`tests/m5n_fast_emu/lane_requests.py:56–93`

Engine failures are generally converted to messages; checker failures are followed by successful `echo` commands. The synthetic 60-second timeout is also shorter than the guard's 120-second wait.

I independently supplied matching two-request logs claiming 24 requests, MTP enabled, zero verified drafts and zero draft comparisons. The checker reported **0 failures**.

### P1-5 — Inherited release-policy failures remain

**High confidence; independently reproduced.**

`ops/kernels/m5n/vj_m5n_ar.hiph:36,105` — prohibited inline loads.  
`ops/kernels/m5n/vj_m5n_moe.hip:9` — two flat operations.  
`ops/kernels/hsaco_gates.txt:1180,1202,1229–1230` — stream-register waivers.

The ten newly introduced kernel entries passed the strict binary gate individually.

### P2 — Decode throughput is not end-to-end throughput

**High confidence.**

`tools/m5n/vj_m5n_engine.cpp:2289–2345,2400–2412`

The numbers exclude scheduler work, cooling, intervening prompts and output. Pending MTP append execution can be charged to a subsequent prefill or excluded diagnostic comparison instead of decode.

## 1. Host integration — CONDITIONAL PASS

For valid depths, I found no incorrect buffer extent, cache base or rollback.

- Eight-row scratch, logits and results fit; four simultaneous draft results exactly fill the 64-byte result allocation.
- Exchange classes 13–20 cover widths 5–8 without collisions; eight tiles suffice.
- Ahead recording uses separate argument banks. Discard restores exchange counters; changed membership and refill invalidate predictions.
- KV, indexer keys, GDP state, convolution and blk.40 offsets agree with their allocations.
- Refill drains pending append work and preserves live hidden rows in `lane_h`. `h2` is transient.
- Position zero excludes old history. Rejected drafts cannot destroy required ring history at supported depth. The `32768/N` admission check is conservative.

`vj_m5n_engine.cpp:498–561,725–745,956–973,2013–2083,2555–2577`; `m5n_spec_engine.inc:135–159,220–245`.

Scheduler unit test passed.

## 2. Kernels — PASS, offline evidence only

`vj_m5n_lanes.hip:19–117`, `vj_m5n_gemv_m_body.hiph:184–222,284–325`, `vj_m5n_attn_body.hiph:294–324`

No arithmetic or consequential cross-lane read defect found. Wide routing preserves the reduction tree and explicit contraction order. The attention change reduces keys in flight without changing accumulation order.

I inspected compiled FMA patterns and independently ran an additional eight-row emulator case with two four-position runs, mixed sparse/dense attention and the emulator's final cache position: **69 comparisons, zero failures**.

All `.co` files match between `t2` and `t3`. Hardware parity remains unproven.

## 3. Heat guard — PARTIAL FAIL

The threshold and hysteresis logic is correct: 82/69 °C stop, 70/62 °C resume. The CPU guard test passed.

No data race or wait inside a submitted launch found. Ahead packets have not been submitted, so cooling does not consume their exchange timeout.

Ordinary lane decode checks frequently. The longest unchecked interval, especially initialization and full prompt chunks, is not thermally qualified. See P1-3.

## 4. Tests — PARTIAL FAIL

The proposed matrix should catch many observable token errors involving refill, sparse transitions, mixed positions, acceptance and rejection.

It cannot reliably establish:

- Near-capacity safety or rejection at each lane limit.
- Actual execution of every width, draft depth, rollback and ahead-discard path.
- Hidden-state or blk.40 corruption that changes draft quality without changing verified output. Draft comparisons reuse the same underlying history.
- Exchange-tag wrap, peer ordering, sensor coverage or timing accuracy.
- Complete request coverage against the original input manifest.

Real-weight prompts are only 31–42 tokens plus 256 generated tokens: none reaches default sparse attention.

## 5. Speed — PASS as active-step accounting only

`m5n_lane_sched.hpp:29–43,220–248`; `vj_m5n_engine.cpp:2400–2412`

Total throughput counts emitted decode tokens, including accepted drafts but excluding each prompt's first output, divided by accumulated timed steps and drafts.

Per-lane throughput divides that rate by the **step-weighted mean active lane count**, not configured lanes or time-weighted concurrency. It is not individual chat throughput or wall-clock service throughput.

No GPU or engine execution performed.

LOCAL USE: FAIL

RELEASE: FAIL
