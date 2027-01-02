---
name: kernel-const-ab-burst-window
description: "A/B a compile-time llama.cpp/HIP kernel constant on the 2x MI50 box: separate build dir via CMake initial-cache file, flags.make proof, one arm per gpuq burst window, output-hash correctness gate."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# A/B a compile-time kernel constant on the 2x MI50 box

For changes like `-DGGML_MMVQ_GCN_RPB24=4` where the knob is a `#ifndef`-guarded
constant in a `.cu` file, not a CMake option.

## 0. First falsify the premise in the code (free)

Read the launch geometry before building. Example that saved a window: rpb in
`mmvq.cu` tiles **weight rows** (`nblocks = ceil(nrows_x / rpb)`, `blockIdx.x`
over `nrows_x`) while `ncols_dst` is a compile-time template for the whole
batch, and the kernel holds `float tmp[ncols_dst][rows_per_cuda_block]`. So
`rpb` cannot change total weight traffic — a "3-row verify reads weights twice"
premise was wrong. Only measure after that check, and say so.

## 1. Build without touching the validated build

Never rebuild the validated `build-gfx906` in place.

```bash
# 1) export the validated build's options into a CMake initial-cache file.
#    Do NOT pass them as -D: values like "-O3 -DNDEBUG" contain spaces and break the CLI.
python3  # read build-gfx906/CMakeCache.txt, keep ^(GGML|LLAMA)_[A-Z0-9_]+$ plus
         # AMDGPU_TARGETS/CMAKE_BUILD_TYPE/CMAKE_HIP_COMPILER/CMAKE_HIP_FLAGS_RELEASE,
         # skip values containing /build-gfx906, emit set(VAR "val" CACHE TYPE "")
cmake -S . -B build-gfx906-<variant> -C /tmp/init.cmake \
      -DCMAKE_HIP_COMPILER=/opt/rocm-6.4.1/lib/llvm/bin/clang++ \
      -DCMAKE_HIP_FLAGS="-DGGML_MMVQ_GCN_RPB24=4"
cmake --build build-gfx906-<variant> --target llama-server -j12   # ~256 s on 24 cores
```

Prove the define landed: `grep -c 'GGML_MMVQ_GCN_RPB24=4'` in
`build-gfx906-<variant>/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/flags.make`
(the baseline cache has `CMAKE_HIP_FLAGS` empty), and that the binaries differ
by md5. Keep the pristine engine copies in `baseline/bin`.

## 2. Window plan: one arm per burst window

`gpuq check` refuses a long window at 150 W (`480s at 150 W exceeds the 180s
burst allowance`). Do not `--override` a power safeguard; instead run **one arm
per <=170 s window, one engine load each**, same cap as the reference numbers,
and pin the output dir so the arms share one series:

```bash
OUT_DIR=/…/runs/<id>-ab ARM=baseline gpuq run --purpose "… arm 1/2" --max-sec 170 --loads 1 -- ./batch/<ab>.sh
OUT_DIR=/…/runs/<id>-ab ARM=rpb4     gpuq run --purpose "… arm 2/2" --max-sec 170 --loads 1 -- ./batch/<ab>.sh
```

If the box is at 100 W (another window set it), record the cap and note that
absolute t/s are not comparable to 150 W references — the delta still is.

## 3. Gates inside each arm

- Prove which engine is loaded from the live process: grep `libggml-hip` in
  `/proc/<pid>/maps`, not from the config you wrote.
- Canonical instrument (same one as the reference number), then a second
  deterministic greedy request.
- **Correctness gate by output hash**: a re-tiling change must produce
  byte-identical greedy text. Divergence = bug, not a tie-breaker.

## 4. Pre-register the verdict

In the script, before running: keep at >= +5 %, drop at <= +2 %, drop on any
output divergence, and state the user's absolute bar separately (e.g. "+12 %
needed for 45 t/s") so the wording cannot drift after seeing numbers.

Working implementation: `$MNT/coding/projects/qwen-opt-854091/batch/mmvq-rpb4-ab.sh`.
