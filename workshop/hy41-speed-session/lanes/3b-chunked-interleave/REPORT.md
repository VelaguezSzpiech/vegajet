# Phase 3B — chunked interleaved prefill

CPU-only implementation and verification complete on `source` base `8c95358675fdb27997be83debc6ad2f543f8d5de`. No GPU access, device runtime execution or queue calls.

Patch: `3b-chunked-interleave.patch` (SHA-256 `33d7c71399b6a0e6cf0b5a78a60ec89a00ddee52fc5172f4ae508778937a59cd`). Only `tools/hy41_prompt.hpp`, `tools/hy41_prompt.cpp`, `tools/hy41/slots/stream.hpp` and `tools/hy41/slots/serve/native_serve.inc` changed. Tests and build products are outside `source`.

## Behavior

- Default `HY41_PREFILL_CHUNK=0` preserves full reads. Example opt-in: `HY41_PREFILL_CHUNK=512 HY41_DECODE_BURST=4`. Settings are parsed as unsigned integers at owner construction. Positive chunks smaller than the service's 128-row tile use one tile; intermediate stops round down to whole tiles. Burst defaults to four, minimum one.
- The lease carries the absolute stop, or zero to finish. A partial reader reserves its ticket and physical slot 0. Only ready decoders are bound during a burst. If the last decoder leaves, the remaining prompt runs uninterrupted. A fenced yield records the frontier; only completion copies to a nonzero destination and emits START. Cancellation releases the reservation without publishing a partial request.
- `Prompt::read` validates nonfinal bounds against the configured batch size, limits host lookahead, and preserves global batch numbering and final-tail decisions. Resumes skip clears. Yields restore decode order without a final rank or hidden-row readback. The existing cancellation sentinel is distinct from `kChunkYield`.

## CPU results

- **PASS** `build/test_chunked.cpp` (ASan + UBSan). Includes the live `native_serve.inc` loop, real slot owner, service, wire protocol, cache plans, bindings and rank commit. CPU doubles supply device data, prompt completion, copy dispatch and decode votes. `build/test.status` summarizes results; `build/test.log` contains the synthetic lifecycle trace.
- Three active decoders + 65,536 tokens: 128 reads at 512 tokens, 127 gaps of four C=3 steps (508 steps **per decoder**), one slot-0 clear for the arrival, 512 progress events, one START and immediate C=4 participation. Zero decoders: one full read. STOP at token 640 and STOP during a burst both released the reader; queued replacements completed. Also passed disabled/unset chunking, rounding, last-decoder exit, a one-token tail, default/custom bursts and slot-0 transfer.
- **PASS** supplemental `build/test_read.cpp` (ASan + UBSan). Compiles the exact extracted `Prompt::read` body against a recording CPU `Impl`, not the device runtime. Checked 64/128-row paths, invalid stops, no cross-boundary lookahead, padding/near clears only once, global progress, cancellation at the boundary, decode-order restoration, tail-only rank/cur and `HY41_PRE_STAMP=auto` (batches 0 and 511 for 64K). Results: `build/read.status`.
- **PASS** GCC 13.3 C++20 `-O2 -DHY41_WITH_PROMPT` builds of `build/engine.o` and `build/prompt.o`, no compiler diagnostics. The engine's undefined `Prompt::read` symbol matches the prompt object's definition. `git diff --check` and reverse patch apply check passed.
- **Existing audit blocker:** `tools/privacy_audit.sh` exits 1 on repository content (e.g. model references and PCI addresses); its history baseline is unavailable in this clone. The audit regex matches 55 files already at HEAD (`build/baseline-privacy-files.log`) and none in the patch. Full audit output: `build/privacy.log`. No unrelated cleanup performed.

These tests verify scheduling and host control flow, not hardware KV contents, token parity, latency or throughput. Each chunk still incurs two weight-order switches, so this bounds the number of prefill batches between decode bursts, not a wall-clock percentile.

## Reproduction from the lane directory

```bash
export TMPDIR="$PWD/build"
for unit in engine prompt; do
  g++ -std=c++20 -O2 -DHY41_WITH_PROMPT -Isource -Isource/include -I/usr/include/libdrm -I../../build/generated \
    -c source/tools/hy41_${unit}.cpp -o build/$unit.o || exit 1
done
awk '/^uint32_t Prompt::read\(/{show=1} show{print} show && /^}/{exit}' source/tools/hy41_prompt.cpp >build/read.inc
for test in test_chunked test_read; do
  g++ -std=c++20 -O1 -g1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie \
    -Isource -Isource/include -I/usr/include/libdrm build/$test.cpp -o build/$test || exit 1
  ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 timeout 30s build/$test >build/$test.stdout || exit 1
done
git -C source diff --check
git -C source diff >3b-chunked-interleave.patch
```
