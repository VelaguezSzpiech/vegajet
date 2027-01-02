---
name: decode-kernel-attribution
description: "Attribute GPU time to decode-only kernels on a llama.cpp/strata-style engine, and run multi-arm GPU sweeps that cannot hang or silently lose arms"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Decode-only kernel attribution + hang-proof GPU arm sweeps

Use when optimizing decode (tokens/s) on a local engine and the profile keeps blaming prefill, or when a multi-arm GPU sweep loses arms.

## 1. Never profile decode with a long prompt in the same run

`rocprofv3 --kernel-trace --stats` aggregates per kernel over the WHOLE run. With a 22K-token prompt, prefill is ~98% of GPU time, so the totals describe prefill and say nothing about decode. Do not draw conclusions from them.

## 2. Slice the decode window out of the per-launch trace

The `*kernel_trace.csv` has `Start_Timestamp` / `End_Timestamp` (ns) and NO duration column. The engine log gives the decode wall time (`N generated in X ms`). Take the last X ms of the trace:

```python
rows = []
for r in csv.DictReader(open(trace_csv)):
    rows.append((float(r['Start_Timestamp']), float(r['End_Timestamp']), r['Kernel_Name'], r['Grid_Size_X'], r['Grid_Size_Y']))
rows.sort()
end = max(r[1] for r in rows)
dec = [r for r in rows if r[0] >= end - DECODE_MS * 1e6]
```

Then aggregate `(End-Start)` per kernel and divide by tokens. Also compute `sum(durations)` vs the wall time: the difference is the launch-gap/sync overhead, and it is usually small (2-3%), so a big apparent "missing time" between a profile and an end-to-end number is almost always a **depth mismatch between the two runs** — check the occupied context before hunting for lost milliseconds.

Grid sizes are reported in **work-items**, not blocks: `Grid_Size_X = blocks * Workgroup_Size_X`.

## 3. Read the distribution, not the mean

A kernel with mean >> median is bimodal — two different products sharing one kernel — not jitter. Print p50/p90/p99/max and the share held by the top 1%. That distinguishes "one slow shape" from "uniform slowness" and tells you whether to batch or to retune.

## 4. Check whether a batched sibling already exists — and which caller is unbatched

Before writing a fused kernel, compare launch counts per token across the related kernels. If `down` and `gu` fire once per layer with `Grid_Size_Y = experts` while the GEMV fires ~6x per layer with `Y = 1`, the batching pattern is already proven in-tree — copy it rather than invent one.

**Do not stop at "experts are unbatched".** A high `Y = 1` launch count is often NOT the expert path at all. Worked example (Ornith 122B, strata q36): 296 `native_mmvq` launches/token looked like serialized experts, but `native_gu_lds_kernel` and `native_down` already batched all 8 experts at `Y = 8` (47 launches/token). The 296 were the **dense per-layer matrices** (qkv+wo, qkv+zg+ssm_out, sh_gate/sh_up/sh_down), because the shared `mmq()` helper batches *tokens* (`for c0 in 0..T step 8`) and decode is T=1, so it emits one launch per matrix. Read the helper, not just the kernel: the unit being batched may be the wrong axis.

Consequence: dense matrices have different shapes and different inputs, so the grid-Y=experts pattern does not transfer. The real levers there are pair-fusing same-shape matrices on one input (gate/up, qkv's three projections) and cutting the launch count per layer.

## 5. Hang-proof multi-arm sweeps

`timeout N flock -w X LOCK env VAR=1 BINARY ...` kills the **flock wrapper**, not the engine grandchild. A hung engine survives, pins the GPU at 100%, and starves every later arm; arms silently vanish from the results table.

```bash
timeout -k 15 "$ARM_TIMEOUT" setsid flock -w 120 "$LOCK" env VAR=1 "$BIN" ... > "$LOG" 2>&1
rc=$?
pkill -KILL -f "$BIN"; sleep 2
grep -q 'generated in' "$LOG" || printf '%s\tFAILED(rc=%d)\t-\n' "$arm" "$rc" | tee -a "$TABLE"
```

Rules:
- `setsid` + `timeout -k` so the timeout kills the process group.
- Refuse to start if `rocm-smi --showpids` shows another process (a foreign residency poisons the number).
- Always write a row, including `FAILED(reason,rc,secs)`; never let an arm disappear.
- Kill leftovers after every arm, before the next one starts.
- **Nested-lock trap:** a shared `common.sh` that does `LOCK=${LOCK:-/path/gpu.lock}` runs BEFORE your `${LOCK:-$OUT/inner.lock}`, so the arm inherits the global lock and deadlocks against the caller that already holds it (dies at `flock -w 120` with rc=1). Override unconditionally *after* sourcing: `LOCK="$OUT/inner.lock"`.
- **Sanity-check the machine state in every row.** A degraded host shows up as a slow *prefill* (e.g. 147.6 vs 181.2 tok/s). If prefill moved, the decode number is confounded — do not report it as a regression or a win.

## 6. Parity gate every kernel change

Compare generated token ids (`gen:` line, or the client's output) against the unmodified engine on the same prompt. A faster kernel that changes ids is a regression, not a win. 64 tokens is a first gate only; use 128+ and repeat the winning arm to prove the number is stable.

## 7. Check whether an opt-in fast path is silently rejecting your shape

A fused kernel guarded by a shape predicate can be dead code on your model without any log line. Example: `shared_gu()`'s fused gate+up+swiglu+q8 path required `n_in/32 <= 64` (n_in <= 2048); a 3072-hidden model needs `nb = 96`, so it fell back to three separate launches on every layer. Grep the guard, compare it against your model's dimensions, and confirm activation from a log line or a profile — "the kernel exists" is not "the kernel ran".
