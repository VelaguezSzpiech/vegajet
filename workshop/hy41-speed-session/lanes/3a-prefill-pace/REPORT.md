# Phase 3A — VrMem1-aware prefill pacing

**CPU verification passed. No hardware run or throughput claim.** Base `8c95358675fdb27997be83debc6ad2f543f8d5de`. Patch: `3a-prefill-pace.patch` (SHA-256 `752bb917ed3892956510e9117ba8c74358493a8cab9d1f9dc080c01357a3cc46`). Only `source/core/heat_frame.hpp` and `source/core/hy41_serve.hpp` changed in git. The test and objects are in the lane's `build/` directory, outside the patch.

## Behavior

- Unset `HY41_PACE_V2` or `1`: prefill uses the existing five-sample peak regulator with chip 78, memory 69, up 3, down 1.5, cap 600, kick 30 and rest 12 s. After a gap >3 s with both readings at least 6 degrees under target, the stored brake decays by `exp(-gap/12)` before the normal update. The VrMem1 floor is instantaneous, not accumulated. `switch_ms()` is `10 * max(0, m - 62)`.
- `HY41_PACE_V2=0`: original `Brake` with its own state and `20 * max(0, m - 58)` switch delay. `warm(first)`, decode `ease_us()`, and the caller's row scaling and division across parts are unchanged.

| VrMem1 | Floor (ms/64 rows) | 128-row floor (ms, existing scaling) |
|---|---:|---:|
| ≤118 | 0 | 0 |
| 119 | 12 | 24 |
| 120 | 35 | 70 |
| 121 | 80 | 160 |
| ≥122 | 160 (regulator only) | Live gate pauses first |

`gate_vrm` and `gate` share the same pulse loop and unchanged `read()` validator. They return only the final admitted frame, never a retired or paused sample. The dispatch gate still requires the diagnostic socket. Only standalone `gate_vrm` without a configured or connected pulse socket recognizes the two-field legacy file (VrMem1 = 0, mtime age ≤750 ms); no failed pulse falls back to this format.

**Important limit:** This checkout already pauses at `vr >= 122`, `j >= 78`, `m >= 68` or a publisher pause bit. Release requires the bit clear and `vr <= 116`, `j <= 72`, `m <= 64` together. The validator still rejects `vr >= 126`, `j >= 81`, `m >= 72`. No site policy or external trip threshold changed. Admitted frames therefore cannot build positive V2 HBM/junction debt in this checkout; the VrMem1 floor is the active prefill control. The 122+ floor and hot-integrator decay were exercised directly, not by weakening the gate. Zero pacing at `(65,76,117)` is verified. Neither absence of future thermal pauses nor 475–544 tok/s follows from CPU tests.

## Verification

- `build/test_pace_v2.cpp`: PASS under GCC 13.3 ASan/UBSan. Direct math (including cap, kick, max vs addition, rest, floor removal) and 35 isolated cases using synthetic atomic publications and a local Unix datagram receiver. Tested default/1/0 through `brake_ms`, switch and warm; pause/resume boundaries and publisher pause; exact exit 75 and pulse diagnostics for stale, future, late, rollback, bad mode, unconfirmed, malformed/truncated, invalid pause and out-of-range frames; legacy handling and mandatory dispatch supervision. See `build/test.log`.
- Existing `test_hy41_serve` and `test_hy41_prefix`: PASS under the same sanitizers (`build/serve.log`, `build/prefix.log`).
- `build/engine.o` and `build/prompt.o`: both compiled without diagnostics (`build/objects.log` contains SHA-256s). No engine execution, GPU access or queue commands.
- `git diff --check`, clean-HEAD `git apply --check` and reverse apply check passed.
- **Pre-existing privacy audit failure:** `tools/privacy_audit.sh` exited 1 on both the clean HEAD and modified checkout (79 matches; history baseline unavailable). `cmp build/privacy-base.log build/privacy.log` passed: byte-identical output. No new matches.

Reproduce from the lane directory:

```bash
set -eu
export TMPDIR="$PWD/build"
flags=(-std=c++20 -O1 -Isource -pthread)
for src in build/test_pace_v2.cpp source/tests/test_hy41_{serve,prefix}.cpp; do
  exe=build/$(basename "$src" .cpp)
  nice -n 15 g++ "${flags[@]}" -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie "$src" -o "$exe"
  ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 nice -n 15 "$exe"
done
for obj in engine prompt; do
  nice -n 15 g++ -std=c++20 -O1 -DHY41_WITH_PROMPT -Isource -Isource/include -I/usr/include/libdrm -I../../build/generated -c "source/tools/hy41_$obj.cpp" -o "build/$obj.o"
done
git -C source diff --check
git -C source diff > 3a-prefill-pace.patch
```
