---
name: ornith-q36-engine-build-and-baseline
description: "Build and serve the Ornith q36 Strata engine, then optimize it for REAL OMP usage at full context (goal: 60-65 t/s in OMP at 262144) — covering the SPLIT_MMQ/split-26 page fault, the two real-use defects (speculation disabled by sampling, depth tax), the regression baselines, and the harness lock trap."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Ornith q36 engine: build it, serve it, measure it inside OMP

**THE GOAL: OMP RUNNING AT 60-65 t/s AT FULL CONTEXT (262144). EVERY FUTURE SESSION TESTS INSIDE OMP AT FULL
CONTEXT. NO EXCEPTIONS.** A benchmark number that does not transfer to a real OMP turn is not a win.

Applies to `~/Desktop/strata-tp-work/src/ornith-q36-2gpu` on workstation (2x MI50, gfx906).

## 0. Real-use policy (user, 2026-11-15 — binding)

1. **Test inside OMP**, at full configured context. Drive the installed `createAgentSession` (or a real client
   against the served endpoint) with real tools and real prompts. `benchC`/`benchP` are regression harnesses.
2. **Configure the engine at 262144**, even when the request does not fill it.
3. **Report both numbers, labelled.** Worked example: benchC 67.8 t/s (synthetic, 98 % acceptance) vs a real
   OMP turn at 21.7K context decoding 19-25 t/s with **0 drafts offered**.
4. **A faster arm that changes the output is a bug**, not a win.

Plan and acceptance criteria: `docs/ORNITH-REAL-USE-PLAN.md` in `~/local-ai`.

## 1. Build in a separate tree (never overwrite the measured binary)

Copy to ext4 (NTFS breaks CMake), patch there, configure with the **exact** option set the baseline used.
Missing any STRATA_* flag yields a 100 %-complete build with **no `strata` binary** — only `strata-plan`,
`strata-gguf`, `strata-dequant`.

```sh
rsync -a --delete --exclude scratch-build --exclude '*.o' \
  ~/Desktop/strata-tp-work/src/ornith-q36-2gpu/ $MNT/coding/projects/<work>/src/
cmake -S $MNT/coding/projects/<work>/src -B $MNT/coding/projects/<work>/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.4.1/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm-6.4.1 -Dhip_DIR=/opt/rocm-6.4.1/lib/cmake/hip \
  -DSTRATA_BUILD_QWEN35_GFX906=ON -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_PORTABLE=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON \
  -DSTRATA_MMQ_TQ_OVERLAY=ON \
  -DSTRATA_GGML_DIR=$HOME/src/strata-0.2.12/build-gfx906/_deps/strata_llamacpp-src \
  -DSTRATA_PLE_FIXTURE_DIR=$MNT/coding/projects/<work>/src/bench/micro
cmake --build $MNT/coding/projects/<work>/build -j $(nproc)
ls -la $MNT/coding/projects/<work>/build/strata   # ~42 MB; absent = configure was wrong
```

Verify the postcondition (binary exists and runs), not the exit code. Do not build during a GPU benchmark.
An external package's `APPLY.sh <target> --check|--build` builds into the **package's** own
`build/gfx906-candidate/strata`, not into the target — check both paths.

## 2. Serving: the SPLIT_MMQ / split-26 page fault

`STRATA_Q36_SPLIT_MMQ=1` with `--layer-split 26` faults the GPU (`Memory access fault ... Page not present` →
SIGABRT) before serving. Not context size, not memory (8.6 GB free at the fault). Bisect at fixed ctx 65536:
split 26 alone OK, +PREFILL_PIPE OK, +MOE_OUT_4K OK, +EXP_MODE=8 OK, **split 26 + SPLIT_MMQ FAULT**, split 25
+ everything **OK**.

**Use `--layer-split 25`.** Verified 262144 / 131072 / 65536 all serve, zero faults.

Serving needs the Strata venv (`$HOME/src/strata-0.2.12/.venv/bin/python -m serve.server`); system python3
lacks `regex`. The OMP acceptance harness needs `(modelRegistry as any).getApiKey = async () => 'local'`
because the prompt preflight asks the registry, not the session's `getApiKey` hook.

## 3. Why real OMP is slower than the benchmark — the two defects to fix

1. **Speculation never runs.** `spec = mtp_d > 0 && !needs_logits()`, and
   `needs_logits() = temperature > 0 || repeat != 1 || freq != 0 || present != 0`. Any sampling parameter
   disables it, so real requests log `drafts accepted 0 of 0`. Fix: greedy requests (free) or sampled
   speculative verification — rejection sampling in `spec_step` (correct production fix).
2. **Depth tax.** benchC decodes at ~256 tokens (43 t/s); real OMP at 21.7-27.7K decodes at 19-25. Only 12 of
   49 layers have KV, so 22K costs ~0.8 ms/token of KV traffic against an observed **+20 ms** — an artifact,
   not physics. Profile 2K vs 22K per kernel before touching anything; the suspect is the split-K decode
   attention materialising `pacc`/`pm`/`pl` partials. Flash-Next on the same silicon showed only 21 % at 68K.

## 4. Baselines (regression harnesses only)

| target | number | harness |
|---|---:|---|
| decode | **65.4 t/s** (C7) | `benchC`, 256-token synthetic list, --max-new 256, medians |
| prefill | **525.5 t/s** | `benchP`, pp4096 / chunk 1024 / piped (quiet 523.1) |

On top of C7: `MOE_OUT_4K` +3.1 %, `+EXP_MODE=8` a further +0.9 % → **67.8 t/s (C9)**. `HIP_SWIGLU_FUSED` and
`LOOKUP` add **0.0 %** on top of C8 — they overlap, gains do not sum. MTP2 collapses to 47.7 in benchC while it
is the best depth on real prose.

```
HSA_ENABLE_SDMA=0 ROCBLAS_TENSILE_LIBPATH=$HOME/gfx906-tensile-63 \
STRATA_DENSE_MMQ=1 STRATA_Q36_SPLIT_MMQ=1 STRATA_Q36_PREFILL_PIPE=1 \
strata --model Ornith-122B-AD-D4.gguf --gpu 0,1 --layer-split 25 \
       --max-context 262144 --chunk 1024 --mtp 3 --max-new 256
```

No engine arch-default applies on gfx906, so every optimization must be named.

## 5. Harnesses that hold the GPU lock

If the caller holds `run/gpu.lock`, `run_engine`'s inner `flock` deadlocks against it and every rung times out
at 300 s with a **0-byte log** — which looks exactly like an engine fault. Point `LOCK` at a private file:
`export LOCK="$OUT/inner.lock"`.

## 6. Keep the evidence honest

Record every run through `scripts/bench_record.py run`, give it a verdict, check output parity. Closed levers:
power cap above 150 W (measured flat), a smaller quant (AD-IQ2_S-IQ2_XS has Q8_0 dense, slower), `EXP_MODE=1`
(changes the ids, doubles prefill).
