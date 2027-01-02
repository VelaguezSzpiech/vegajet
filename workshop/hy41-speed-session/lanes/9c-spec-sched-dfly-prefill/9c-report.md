# Lane 9C — offline results

**Verified:** gfx906 static limits and CPU differentials. **Not measured:** MI50 execution, throughput, bind time, acceptance rate, or prefill wall-time savings. The requested percentage and millisecond targets are not results. No hardware run or external trace access was performed.

## 1. Peer fill

`HY41_WIDE_PEER_FILL=1` is opt-in. The actual `propose_batch` caller is `SlotOwner::next` in `tools/hy41/slots/stream.hpp`; `native_serve.inc` supplies its compact draft callback. The owner reads the flag once. The normal confidence prefixes and copy matches are computed first. If ordinary rows exceed four, any prefix reaches two, or there is a copy hit, the same offers are extended to their safe quotas. A bad token or non-finite confidence still ends the prefix. There is no second draft call. Disabled, unavailable, budget/context-limited and copy-only homes cannot acquire invented tokens. The existing target vote, mismatch, cancellation, EOS, commit and pool-boundary logic is unchanged.

## 2. DFly2.1

Use `HY41_WIDE_DFLY_BATCH=1 HY41_WIDE_DFLY_FUSED=1 HY41_WIDE_DFLY_FULL=1` on the existing wide Q8/screen arm. FULL defaults off, requires FUSED, and leaves N=1 alone. Include the five new modules below alongside the original paired-product module. Startup checks all exported symbols. The `vj_dfly2_*` B6/other-model kernels are not the `EngineDraft::step` path.

* A second grid dimension selects each slot's validated solo argument record. X and block geometry stay unchanged. `compile_grids` validates every workspace/anchor/residue plan before serving. Private cache, rotary, status, picked-token, scratch and result pointers are taken from the actual plans, not reconstructed from a common stride. The largest explicit packet is 672 bytes (plus 256 implicit fits the 1024-byte ring slot). No new VRAM staging or host round trip.
* The existing paired Q8/HS products are retained. The new grids cover embedding, copy/start, fusion, norms, KV append and RoPE, split Q/score/softmax/sum/value, SiLU, one-row Q8 input and correction products, bounds/confidence including stop/wide, exact BF16 winner search and results. The score kernel streams keys into 12 accumulators. The BF16 pick streams surviving rows rather than reserving the entire hidden vector in LDS. The rotated wide bound consumes one correction at a time. These preserve per-output accumulation, xor reduction order and tie rules.
* In the three tested arms every **local** stage is batched. The 16 shared two-bank TP3 exchanges per request, including the final peer vote, stay serialized and retagged in queue order. Combining them without private inboxes or a new barrier protocol would race. Initial per-slot rotary copies and five padding clears remain separate. Unlisted variants (e.g. optional `hshare` score/sum) keep their solo dispatches. No claim of multi-slot BAR0 fusion.

Measured **plan dispatch counts per card**, excluding six initial copies per slot. Each pair is FUSED → FULL, not timings:

| Arm | N=2 | N=3 | N=4 |
|---|---:|---:|---:|
| site + duo + skip + wide | 180 → 119 | 257 → 135 | 334 → 151 |
| lines, no duo | 228 → 143 | 329 → 159 | 430 → 175 |
| cells + duo | 200 → 129 | 287 → 145 | 374 → 161 |

## 3. Prefill progress

The reported ramp is **not evidence of an O(prompt length) operation in `StreamService::progress`**. That function advances one frontier, logs and flushes one lifecycle line and sends one tagged READ. The prompt fingerprint is computed once in `begin`. The old `progress_us` interval also enclosed `pause_slots()`, including `Serve::ease_us()` followed by `sleep_for`, heat/quiesce checks, pipe pumping and a possible one-shot prefix save. `Serve::Brake::step` integrates a five-sample thermal peak at intervals of at least 0.2 s, adding 0.2 ms per positive degree per update up to 15 ms, plus a separate instantaneous kick. At fixed HBM 70 °C / junction 75 °C the CPU test reproduces **10 ms at update 50** with no growing history. This is a plausible ramp mechanism, not confirmation of temperatures in the cited run. `p8-c2-mri/run.stderr.log` was outside the mandatory lane boundary and was not opened.

There was an actual linear scan in the callback's `server.pump()` path: `StreamWire::poll_commands` searched an incomplete following GEN from byte zero on every poll. It now remembers the searched prefix and compacts consumed frames once per read, not per message. Idle polling is O(1) in buffered prompt length; new data and completed command parsing still cost work proportional to the bytes received. This only saves scan work if there is a partial frame.

The native READ callback now performs only bounded reporting. `Prompt::read` runs the idle-card boundary hook immediately afterwards, in the original order, before checking cancellation. The prefix save point is computed once per read. PREINTERVAL fields are unchanged; boundary service, pacing and any snapshot now count in `breathe_us`, not `progress_us`, and remain in `wall_us`. No safety delay or wire flush was removed. This is **timing attribution, not a 10 ms wall-time win**. A blocked client or stdout can still delay a READ.

## Static gate

`hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20 -I. -Iinclude`. The installed compiler emits a bundle; the gfx906 ELF was extracted with the LLVM offload bundler. `llvm-readelf -n` and `llvm-objdump -h -d` are retained in `build/*.meta` and `build/*.isa`. Rebuilding all six objects reproduced identical SHA-256 values. `tools/vj_strict_gate.py --max-vgpr 40 --max-lds 4096 --require-abi-set` passed all 28 symbols with host-derived sizes, locally compiled `vj_isa_scan`, `vj_hsaco_gate` and updated manifest. All wave64, zero SGPR/VGPR spills, zero scratch/dynamic stack, zero LDS-direct dword loads, flat accesses and `s_bfe_i64`.

| `build/` object | Symbols | Max VGPR | Max SGPR | Max LDS B | Whole .text B |
|---|---:|---:|---:|---:|---:|
| `vj_hy41_draft_batch.hsaco` (prior products rebuilt) | 2 | 35 | 100 | 4096 | 14748 |
| `vj_hy41_draft_batch_attn.hsaco` | 5 | 28 | 29 | 3072 | 8652 |
| `vj_hy41_draft_batch_duo.hsaco` | 6 | 32 | 48 | 1040 | 9324 |
| `vj_hy41_draft_batch_lc.hsaco` | 3 | 26 | 48 | 4096 | 8024 |
| `vj_hy41_draft_batch_ops.hsaco` | 8 | 27 | 29 | 1024 | 5868 |
| `vj_hy41_draft_batch_pick.hsaco` | 4 | 34 | 48 | 1040 | 9212 |

## Verification

G++ C++20, `-O2 -DHY41_EMU -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie`. The existing emulator exits fibers by an assembly stack switch rather than returning; the first fully inlined run reported an ASan stack underflow on reused fiber storage in the existing paired Q8 test. `-fno-inline` for emulator code keeps instrumented local frames out of the non-returning trampoline. Both sanitizers remained enabled.

* `build/spec.log`: wide speculation PASS, C=2/3/4 exhaustive mixed passes, copy hits, low confidence, peer order, cap and invalid-offer tests, rejected tails, default and invalid flags.
* `build/full.log`: draft batch PASS, TP3 packet and result differential against true-position solo plans, wrap, rank faults, N=1..4. `HY41_EMU_GRID_HEAD` executes the actual paired screen and 2D bound, exact pick and result kernels on one synthetic vocabulary tile, comparing all three token and confidence bit patterns with solo. Peer vote simulated.
* `build/grid1.log` … `grid5.log`: 81 bytewise comparisons over N=2,3,4, covering all 26 new exports, including masked attention, inactive storage, tie, empty candidate, gated pick/correction and different rotary/pool choices. **0 ULP on tested fixtures**, not a full five-layer real-model TP3 execution.
* `build/service.log`: 513 single READs including partial last tile, fragmented 65,537-token following GEN, repeated idle polls, STOP, tags, frontier rejection and deterministic brake ramp PASS. `build/serve.log`, `copy_draft.log`, `draft_duo.log`: PASS, including 3,000 skip trials. `build/host-build.log`: merged engine and prompt `-DHY41_WITH_PROMPT -fsyntax-only` PASS.
* Extra legacy `test_hy41_draft_hs` leaked 12 aligned fixture allocations (10,387,456 B). No changes to that unrelated source: `build/test_hs_clean.cpp` differs only by freeing those buffers. The cleaned rerun passed under both sanitizers (54 slots equal in ID and score bits; deliberately falsified bounds detected). See `build/draft_hs.log` and `build/hs_clean.log`.

Reproduce from the lane root: `bash build/compile '' attn duo lc ops pick`, `bash build/gate`, `bash build/tests`. `build/env` points Git at a temporary lane-local index because the supplied linked checkout's Git directory is outside the permitted tree. Original files were indexed before editing and new files added with `git add -N`. `9c.patch` is the resulting `git diff --full-index`; `git diff --check` and reverse-apply checks passed.
