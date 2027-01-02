# Phase 0A — raw MRI telemetry

**CPU build and isolated telemetry checks: PASS.** Base `212be3b`; patch `0a-mri.patch`. No GPU access or engine execution. Hardware coverage, clock behavior and token parity remain unverified.

## Changes

- `tools/hy41_engine_rows.inc` records a start stamp and one end stamp per decode list launch. The existing 4,096 × 8-byte buffer per card admits 4,095 launches; `kRoomDecode` and VRAM allocation are unchanged. Sampled passes fence all cards every 900 launches to retire the runtime's 2,048 kernarg slots. Controls retain the original dispatch barriers and submission path. Split volatile result initialization into separate writes for C++20.
- `tools/hy41/slots/serve/native_serve.inc` samples the first non-rebound decode step per width or binding wave; `HY41_MRI_ALL=1` samples every steady step. `PH1`/`PH1GPU` remain on stdout. Compare `rebound=0 sampled=0` controls. Prefill uses occupied, noncancelled slots including the reader: `SlotOwner::width()` throws outside a decode lease.
- `tools/hy41_prompt.hpp` and `tools/hy41_prompt.cpp` add prompt metadata, shared CSV output and bounds-checked N+1 prefill stamps including launch zero. `HY41_PRE_STAMP=auto` (also the default with nonempty `HY41_MRI_OUT` and unset selector) captures batch 0 and the actual final batch. Middle batches are unstamped; automatic mode logs `PREINTERVAL` on stderr. Numeric selectors and legacy `last` (penultimate batch) remain supported. `PRESTAMP` remains on stdout.

## CSV

`MRI_RAW,card,epoch,launch_idx,layer,kernel,what,start_tick,end_tick,phase,mode,width,rows,row`

One row per card and model-list launch, ordered by card then zero-based index. `layer=-1` denotes non-layer work. `what` delimiters are sanitized. `decode`: width is action count; rows/row are the launch's row count and starting row. `prefill`: width is active occupancy; rows/row are `p.N` and batch index. Width 1 is `serial`, otherwise `joint`. One shared append stream for nonempty `HY41_MRI_OUT`, otherwise stdout; flushed per sample. Adjacent raw ticks include instrumentation and any intervening waits, pacing or fences, not isolated kernel execution time.

## Verification

- GCC 13.3, `phase1-1229/v3/build.sh` C++20 flags for both objects. Linked `build/hy41_flash` (0400) with local `engine.o`, `prompt.o` and the other eight `tag-host-a1` objects. Final compiler/linker logs empty; SHA-256 `bb6de3d938ae00f71f6fae3e2dd6a97d69e4fc3210a8facd5d88841c600cc30d`.
- `python3 -B build/verify.py`: extracted C++ paths with synthetic three-card queues and real slot leases passed serial/joint transitions, same-width rebind, controls/all, unequal segmented lists, single/final batches, exact CSV, append/stdout, 4,095/4,096 boundary, scratch exhaustion, backward ticks and output-open failure.
- `git diff --check` and forward/reverse patch checks passed. Repository privacy audit failed on pre-existing matches elsewhere (`build/privacy.log`); its patterns passed on all four edited files and the patch.
