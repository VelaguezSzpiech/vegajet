---
name: mi50-kv-depth-matrix
description: "Run a depth-conditioned KV/cache matrix on the 2x MI50 box (prefill and decode at 62.5K/125K/187.5K/250K populated tokens inside 1,800 s gpuq windows), with correct measurement basis, deadline arithmetic and leak-safe teardown."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Depth-conditioned KV matrix on 2x MI50 (llama.cpp container stack)

Use when the question is "how does this model behave at depth N" rather than "how fast is it". Short-prompt
benchmarks do not answer it: on Qwen3.8-27B f16 vs q8_0 KV *reversed sign* between short prompts and a populated
context.

## Non-negotiables

1. **Label the basis of every cell.** "Cold from 0", "incremental from X" and "allocated" are different
   quantities. A cold 187.5K prefill and an incremental 62.5K step report the same column name and differ by 2×.
2. **Populate incrementally.** Cold prefill cost grows with depth: Qwen 27B f16 needs 992 s for a cold 187.5K but
   only 235 s for the first 62.5K. Reach 250K as 62.5 → 125 → 187.5 → 250, never as one cold request.
3. **Do the deadline arithmetic before queueing.** Budget = window cap − load (~30 s) − teardown (~10 s). Each
   depth's request timeout is `remaining − 40 s`; sum the *measured* per-depth costs and require ~20 % headroom.
   Qwen q8_0 to 250K does not fit by either route (1,730 s, and 1,683 s + overhead); f16 fits in 1,510 s.
4. **Always run a decode probe at the deepest populated depth** (`max_tokens` 32, `cache_prompt: true`). Decode
   falls steeply with depth — 39 t/s @12K → 23 t/s @250K on Qwen — and that is the number a user feels.

## Procedure

- Assert the depth from the engine's own `prompt_n + cache_n`, never from a word count. Estimate served
  tokens/word from a prior run's `prompt_n`, not from `llama-tokenize --file` (it adds a BOS per line).
- Run one depth matrix per window (`gpuq run --max-sec 1800 --loads 1`), arm script writes
  `deep-result.json` after **every** depth so a deadline kill leaves the curve intact.
- Launch arms detached (`setsid nohup … </dev/null &`) and queue them through a retry wrapper: `gpuq`'s state
  lock can time out under contention and silently drop the queue slot.
- Before each arm: assert the engine loads, the split mode and `n_ctx_slot` from the log; record caps as read
  (never write a shared-host power cap).
- After each arm: `sudo docker ps` + VRAM. A killed wrapper leaves a `--rm` container holding ~16-20 GB while
  `gpuq` reports the window free. Do **not** use `/dev/class/kfd/...` (does not exist on this box) — the real
  path is `/sys/class/kfd/kfd/proc`, and in external mode the engine under test legitimately holds it.
- Never edit a script while an instance is running (bash resumes at a byte offset; this has corrupted a window).

## Reading the result

- Compare KV types only at equal populated depth and equal cap; power level changes everything (this box's
  100 W cap costs ~14 % decode versus 150 W).
- Keep a per-prompt view alongside the aggregate for coding models: a change that lifts the aggregate while
  slowing the code prompts is not an improvement.
- If a cell resists two honest routes, report it as *measured unobtainable* with both routes' costs — that is a
  property of the configuration, and on Qwen it was itself the reason to prefer f16.
