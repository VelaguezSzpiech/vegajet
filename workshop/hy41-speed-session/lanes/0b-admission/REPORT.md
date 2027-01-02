# Phase 0B — replicated native HY41 admission

**CPU planner: PASS.** All six maxima admitted on all three ranks; all six next aligned contexts rejected on rank 0. This is a byte-exact result for the specified arena plan, not a physical VRAM peak measurement or a hardware correctness test. No GPU runtime was executed, no device was accessed, and no queue commands were used.

Source base: `212be3b623632966569d64f47642d39516235366`. All paths below are relative to `/srv/dev-bulk/builds/hy41/multi-opt/lanes/0b-admission` unless absolute.

## Exact maxima

Arena per rank: **32,266,780,672 B** (30.05 GiB rounded up to 2 MiB). Required free: **314,572,800 B** = 209,715,200 B reserve + 104,857,600 B additional headroom. Maximum `raw_taken` per rank: **31,952,207,872 B**. Context includes prompt and output per slot. Draft means Q8_0 DFly2.1 residency; private speculation is off in every row.

| C | KV | Draft | Max context | Taken R0 (B) | Taken R1 (B) | Taken R2 (B) | Free R0 (B) | Free R1 (B) | Free R2 (B) |
|--:|:---|:------|------------:|-------------:|-------------:|-------------:|------------:|------------:|------------:|
| 2 | Q5 | on  | 491392 | 31950924800 | 31884122368 | 31852681472 | 315855872 | 382658304 | 414099200 |
| 2 | Q5 | off | 564736 | 31952068864 | 31885282816 | 31863508480 | 314711808 | 381497856 | 403272192 |
| 2 | Q8 | on  | 346624 | 31951688704 | 31884886272 | 31853445376 | 315091968 | 381894400 | 413335296 |
| 3 | Q5 | on  | 309120 | 31950982144 | 31884179712 | 31852738816 | 315798528 | 382600960 | 414041856 |
| 3 | Q5 | off | 358016 | 31952076032 | 31885289984 | 31863515648 | 314704640 | 381490688 | 403265024 |
| 4 | Q5 | off | 242816 | 31950749952 | 31883963904 | 31862189568 | 316030720 | 382816768 | 404591104 |

| C | KV | Draft | Free at max R0 / R1 / R2 (MiB) | Above reserve R0 (MiB) | Rejected context (+128) | Free R0 there (B) | Shortfall (B) |
|--:|:---|:------|:--------------------------------|----------------------:|------------------------:|------------------:|--------------:|
| 2 | Q5 | on  | 301.224 / 364.931 / 394.916 | 101.224 | 491520 | 314467328 | 105472 |
| 2 | Q5 | off | 300.133 / 363.825 / 384.590 | 100.133 | 564864 | 313323264 | 1249536 |
| 2 | Q8 | on  | 300.495 / 364.203 / 394.187 | 100.495 | 346752 | 313113600 | 1459200 |
| 3 | Q5 | on  | 301.169 / 364.877 / 394.861 | 101.169 | 309248 | 313678848 | 893952 |
| 3 | Q5 | off | 300.126 / 363.818 / 384.583 | 100.126 | 358144 | 312594176 | 1978624 |
| 4 | Q5 | off | 301.390 / 365.083 / 385.848 | 101.390 | 242944 | 313216768 | 1356032 |

## Reference checks

| C | KV | Draft | Context | Free R0 / R1 / R2 (B) | Free R0 / R1 / R2 (MiB) | Verdict |
|--:|:---|:------|--------:|:-----------------------|:-------------------------|:--------|
| 2 | Q8 | on  | 262144 | 1372548096 / 1439350528 / 1470791424 | 1308.964 / 1372.672 / 1402.656 | pass |
| 3 | Q5 | on  | 262144 | 830235648 / 897038080 / 928478976 | 791.774 / 855.482 / 885.467 | pass |
| 4 | Q5 | off | 247552 | 212201216 / 278987264 / 300761600 | **202.371 / 266.063 / 286.829** | historical match; reject under new floor |

Historical raw taken: `32054579456 / 31987793408 / 31966019072` B, identical to `phase1-1229/v3/cpu/result.txt`. `admission.csv` includes all 19 maximum, next, reference and historical rows, including C=4 at 262144, where the plan exceeds the arena. Signed negative free bytes denote a deficit.

## How the bytes were counted

- `calc_admission.cpp` reads the first entry of `/srv/dev-bulk/builds/hy41/cert-1229-1229/slots/serve/full/fast/passive-1/A4/build/engines/hy41/models.size` and checks its length. Pinned GGUF: `/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf` (72,238,177,280 B). `Loader::open` and `Loader::plan` with the engine's full packing flags and allocation rounding return weight bytes `24673741824 / 24607546368 / 24585821184`.
- `Room` charges `kRoomDecode[1] = {1118287360,1118073856,1108407296}`; only for draft-free profiles subtract `{802902784,802886400,793219840}`. A separate CPU `EngineDraft::open` counter verified all three omitted sizes.
- Use `RowAlloc` with `kSiteRowsMax` for both paths. Charge the aligned `alloc_step` + `far::alloc` delta relative to `alloc_step` at 2048, plus `(C-1) * NativeState(context,format).bytes()`. Invoke the actual extracted `Prompt::plan(room,31,context,128,format)`. Use `raw_taken = room.sum(rank) + 526080`, **not** the rounded `ROOM` log. Admit iff every rank has at least 314,572,800 B left.
- Exhaustive scan: 8,176 aligned lengths per profile (2176 through 1048576 inclusive), 49,056 candidates total. No interpolation or monotonic search: `wide_routers` removes 246 MiB per rank above 262144. The separately extracted engine CLI and planner matched all admitted table entries byte-for-byte; each +128 rejection named the exact calculated rank-0 byte count.

## Host changes

`source/tools/hy41_engine.cpp` accepts first-option `--slot-width 2|3|4`, requires private serving and checked bounds, and freezes the owner's context/format after parsing. C=2 and C=3 load DFly2.1 by default; `--no-draft` omits it and allows omitting both draft paths. C=4 always omits it. The draft-capable arm is still required. `PRIVATE_MODE` distinguishes residency from speculation. `BOUNDED_ROOM` reports reserve and additional headroom separately. There is no bypass of the 300 MiB floor. The post-load exact committed-byte check remains in place.

Native layout, rebinding, snapshots, clears, trace KV, READY and the wire frame limit follow the configured geometry. The two-argument `SlotOwner(capacity, context)` defaults to Q5; the engine supplies the selected format. Budgets range from 1 through `context - first` for eligible deep prompts; sequence, vocabulary, exact stops, cancellation and pending bounds remain checked. `stream_wire.hpp` also needed changing because it used the old static context for both prompt and frame limits.

No edits to `native_serve.inc`, `hy41_engine_rows.inc`, `hy41_prompt.hpp` or `hy41_prompt.cpp`. `plain4` is an alias for the replicated mode to preserve the existing include interface. The Lane 0A include still restricts its optional full-step sampling to four active rows.

## Build and verification

- GCC 13.3.0, C++20, `-O1 -DHY41_WITH_PROMPT`. `build/engine.o` compiled and `build/hy41_flash` linked with the v3 recipe's pinned `tag-host-a1` objects. Two pre-existing C++20 volatile-assignment warnings in untouched `tools/hy41_engine_rows.inc:223`; no errors. Linked binary left mode 0400 and never run. See `build/engine.log`.
- `cpu/room` uses `cpu_bounded.py`, the v3 substitution of `raw_taken(c)` for the obsolete fixed expectation, `core/gguf_reader.cpp`, `fake_kfd.cpp`, section GC and `VJ_CPU_STANDIN`. Symbol check excludes device methods except `PackItem` metadata. `check_room.py`: **54/54 passed**, including 6 maxima, 6 next-step refusals, 6 reference points, historical rejection, 12 minimum-length configurations and 23 negative controls. See `cpu/result.txt` and `cpu/transcript.log`.
- `host_test.cpp`: **pass**, also under ASan+UBSan. 24 width/format/context combinations, synthetic address extents, snapshots, clears, relocation, rebinding and reuse, incompatible owners/layouts, bounded gate, queue and budget checks, 16,384 synthetic commits through length termination, a 247,553-token Q8 frame with `READY 346624 3`, and the draft byte counter. See `cpu/host_result.txt` and `cpu/host_san.txt`.
- `git diff --check` and `git apply --cached --check` passed. The ten-file `0b-multiwidth.patch` is exactly `git diff` from `source/`; calculator, test sources and reports remain outside that repository. Patch SHA-256: `a435f3af6ce04ba3ad09027127d966e2b6389f89e10b0bd2e00940133686cdba`.

Reproduce from this lane (CPU only):

```sh
bash build.sh all
./calc_admission > admission.csv 2>cpu/weights.txt
python3 -B check_room.py > cpu/result.txt
HY41_TRACE_COMMITTED=2 HY41_RESET_FAR_PADDING=1 ./cpu/host_test > cpu/host_result.txt
git -C source diff --check
git -C source diff > 0b-multiwidth.patch
```
