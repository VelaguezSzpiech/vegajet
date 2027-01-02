---
name: gpuq-arm-measurement-discipline
description: "Run gpuq-window A/B measurements on the 2x MI50 box: detached launches, retry-wrapped queueing, per-arm artifacts with a fixed greedy text check, built-in spec/op profilers, and long-context depth matrices."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Measure engine configurations on the 2x MI50 box inside gpuq windows

Use when an engine/configuration question must be answered with numbers on this box (llama.cpp or any
gpuq-served engine): single-factor A/Bs, KV-type matrices, depth curves, or "is X the bottleneck".

## 1. Pre-flight (never skip; two of these have cost whole windows)

- `gpuq status`: note caps, VRAM, kfd, and whether a queue exists. Caps are inherited state — record them,
  never write them.
- Leak check: `sudo -n docker ps` plus per-card VRAM (`mem_info_vram_used`). GPU-process accounting is
  `/sys/class/kfd/kfd/proc`; `/dev/class/kfd/kfd/proc` does not exist and prints 0 always (a silent lie).
- `bash -n` every script that will run, and dry-run it if it supports `DRY_RUN=1` (print the exact argv
  before spending a load).
- Do not edit a script while an instance runs it — bash resumes at a byte offset. Stage edits between windows.

## 2. Launch discipline

- Launch detached so a tool-job deadline or session restart cannot kill the wrapper:
  `setsid nohup bash ./runner.sh >>/tmp/arms/name.log 2>&1 </dev/null &`
- Wrap `gpuq run` in a retry loop that re-queues on non-zero exit. Its state lock times out under
  contention (`StateLock: could not acquire state.lock within 10s`) and the client dies, silently dropping
  the queue slot.
- `--loads` is capped at 4. Budget ~100 s per arm (engine load 27-30 s + a 20-prompt suite at 47-56 t/s).
- One window per session. Chain sequential windows from a script rather than holding two clients.

## 3. Per-arm artifacts that make comparison mechanical

`engine-command.txt`, `server.log`, `<suite>.out`, `telemetry.csv` **sampled every 2 s during the arm**
(a single post-run sample only shows idle), and a fixed greedy prompt's text (`fixed.txt`) so a sampling or
numerics change cannot hide behind a throughput number.

Compare two arms with a script that prints the aggregate, per-prompt deltas (flag prompts >3 % slower —
aggregate gains that slow the code prompts are not gains for a coding workload), and text identity.

## 4. Cheap profiling before any code change

- `LLAMA_SPEC_TIMING=1`: per-draft wall clock — catch-up, decode submit, sample, **GPU wait**, and the
  "between draft calls" remainder (the target forward). Use it to decide whether host sampling or the
  forward is the cost before building anything.
- `GGML_CUDA_OP_PROFILE=3` (async; mode 1 syncs per node) for per-node GPU totals, `_TRACE=<dev>` for
  execution order. Requires `GGML_CUDA_DISABLE_GRAPHS=1` and a **graceful stop** (`docker stop`, not
  `rm -f`) so the exit table is flushed.
- Read mean busy watts and mean sclk from telemetry when comparing arms taken under different caps: on this
  box throughput tracks the clock, and the clock tracks the power cap.

## 5. Depth/long-context matrices

- Populate cumulatively and only append the delta (`target - measured_depth`), never a fresh full prompt:
  appending `depth/TOK_PER_WORD` words on top of existing text overshoots the context and returns HTTP 400
  "exceeds the available context size".
- Budget from measured rates: a cold 187.5K prompt on this box costs ~1,160 s of a 1,800 s window, so 250K
  cannot follow it; start such a window at ~125K so the last step keeps headroom (~520 s of prefill).
- Schedule by expected seconds, keep partial results, and let the arm deadline (not the window cap) protect
  the teardown.

## 6. Acceptance

A verdict on this machine needs a real agent turn, not a synthetic suite: run the fixture repair task and
read the JSON (`task_success`, `tests_exit_after`, `tests_unchanged`, `files_changed`). The fixture's
`Ran 8 tests ... FAILED (failures=5)` line is its **pretest** and is expected.
