---
name: gpu-window-depth-matrix
description: "Measure KV-type and context-depth matrices (prefill and decode at 62.5K/125K/187.5K/250K populated) inside fixed-length gpuq windows on the 2x MI50 box, without an external profiler, and avoid the instrument defects that silently invalidate such runs."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Depth / KV-type matrix inside a fixed GPU window

Goal: answer "what does this engine cost at a populated context of N tokens, for KV type X vs Y" using only
what the engine and the machine expose, in windows capped at 1,800 s.

## 1. Timing arithmetic decides the window plan (measure it, do not guess)

Prefill cost grows with populated depth, so a *cold* deep prompt is the expensive case:

| jump | measured cost (q8_0, 2x MI50, 100 W) |
| --- | --- |
| 0 -> 62,500 | 256 s |
| 62,500 -> 125,000 | 386 s |
| 125,000 -> 187,500 | 450-513 s |
| 187,500 -> 250,000 | 518-520 s |
| cold 0 -> 187,500 | 1,160 s |

Consequences that cost windows when ignored:

- A cold 250K prompt **cannot** be prefilled in one 1,800 s window. Always populate **incrementally** and
  reuse the engine's own prefix cache (`cache_prompt: true`), which is what makes 250K reachable at all.
- Budget the arm deadline as `window - load(30 s) - teardown(10 s) - 60 s`, and check the *last* step: it gets
  `deadline - elapsed` as its request timeout. A 250K step that needs 520 s while only 505 s remains will time
  out by seconds and lose the row (it happened). Start the window at 125,000 rather than 0 to buy ~400 s.
- f16 KV prefills **~17 % faster** than q8_0 at depth, which is often exactly the margin that lets 250K fit.

## 2. Instruments that need no profiler

- `LLAMA_SPEC_TIMING=1` (llama.cpp spec): per-draft wall clock — catch-up, decode submit, sample, **GPU wait**,
  and "between draft calls" (= the target forward). One arm tells you whether host work or the forward costs
  the token.
- `GGML_CUDA_OP_PROFILE=3` (+ `GGML_CUDA_DISABLE_GRAPHS=1`): async per-node GPU totals; `_TRACE=<dev>` prints
  execution order. Mode 1 syncs per node and only gives shares; mode 3 keeps the queue full. The table prints at
  process exit, so stop the engine **gracefully** (`docker stop -t 60`) or it is lost to SIGKILL.
- The engine's own `/v1/chat/completions` `timings` block gives `prompt_n`, `cache_n`, `predicted_n/_ms`,
  `draft_n/_accepted` — enough for prefill t/s, decode t/s and acceptance per depth. Assert `depth_ok` from
  `prompt_n` rather than trusting your word-count estimate.

## 3. Comparability rules that keep a matrix honest

- Record the **basis** of every cell: cold-from-0 vs incremental-from-previous. Two numbers at "125K" can differ
  by 18 % purely by basis.
- Record **power caps and the busy mean clock** with each arm. On this box decode tracks the cap: mean 100 W /
  1232-1249 MHz at a 100 W cap versus 1533 MHz at 150 W caps (47.9 vs 56.66 t/s, identical output).
- Pair arms inside one window when the question is a difference (KV type, draft depth): engine loads are ~28 s,
  so 4 arms fit a 1,200 s window and the comparison stops depending on the day.
- Emit a **fixed greedy prompt per arm** and diff the text. A sampler or cache change that alters tokens must be
  visible, not hidden behind a throughput number.

## 4. Failure modes that silently void a run (all hit in one session)

- **Never edit a bash script while an instance runs it** — bash resumes at a byte offset; a mid-run edit made a
  live arm execute a branch that was not in its plan.
- `docker run --rm` client that exits abnormally leaves the container holding ~16-20 GB/card while the broker
  says the window is free: check `sudo docker ps` and VRAM (~20 MB idle) before believing any status line.
- `ls /dev/class/kfd/kfd/proc` never exists on this box (the real path is `/sys/class/kfd/kfd/proc`), so a
  "kfd_users=0" gate passes vacuously for hours — and once corrected, an idle-machine gate will refuse in
  *external* mode where the engine under test is itself the kfd holder. Make such gates mode-aware.
- `gpuq run` acquires its state lock non-blocking; under contention it raises `StateLock ... within 10s` and
  **silently drops the caller's queue slot**. Wrap queued windows in a retry loop.
- Launch windows detached (`setsid nohup … &`) with a watchdog that removes the container once the wrapper is
  gone, so tool/session lifetimes cannot kill a 30-minute measurement.
- Max declared loads per window is 4 (`--loads 6` is refused).

## 5. Reporting

Separate *allocated* context from *populated* depth in every sentence; report decode-at-depth (what a real
session feels) next to short-prompt suite numbers (what a benchmark headline quotes); and state the power cap
that produced each number, because on this machine that is the difference between 47.9 and 56.66 t/s.
