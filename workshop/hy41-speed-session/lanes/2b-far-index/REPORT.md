# Phase 2B — independent far indexing (offline)

**CPU parity, gfx906 object gates and C++20 link: PASS. No GPU execution or timing.** Base `d8e130858d12c4c5b1566216d3e8f199e1b0f716`. All paths below are relative to `/srv/dev-bulk/builds/hy41/multi-opt/lanes/2b-far-index`.

## Integration

- `2b-far-index.patch` is exactly `git -C source diff` after intent-to-add. It changes only `core/hy41_indep_far.hpp`, `ops/kernels/vj_hy41_indep_far.hip`, `core/hy41_rows_step.hpp`, and `core/hy41_far_step.hpp`. `git diff --check` and reverse application check passed. No edits to other lanes or serving code.
- **Required for a fresh engine build:** also apply `build/manifest.patch` (five `stream` entries) to the shared `ops/kernels/hsaco_gates.txt` and regenerate the gate table. That file is outside the assigned four, so the manifest change is supplied separately. The existing runtime rejects unlisted symbols even when the flag is off if the object is present in `mod/`. The local linked engine and strict gate include the entries; their generated table minus these five entries compares identical to the pinned table. Include `build/vj_hy41_indep_far.hsaco` in the fused module directory and regenerate the module checksums when packaging.
- `VJ_HY41_INDEP_FAR=1` enables the hook for `o.independent`, M=2–4 only. Each successful fusion retains a barrier between sites. The default, single-row, consecutive-row, query and incompatible scalar paths remain unchanged. This targets replicated private KV slots, **not `--striped-raw`**: that separate mapped-store router requires scalar opcodes and per-slot packing fences. Do not enable this switch for that mode. The mirrored/striped **index** partition at `kMirrored` is supported independently of that storage mode.
- The index declarations in this checkout are in `core/hy41_attn_layout.hpp`, not `core/hy41_attn_index.hpp`. `far_store` really clears `reset[0]` even for one row. The descriptor includes its strided base and resets all 144 words per row before scan, including incomplete pools. Pack takes two groups per row; the second is idle for scalar inputs, just as in the reference.
- The host validates shared arguments, canonical `scan_part(own,card)`, shape, address ranges, write separation and stride representability. Nonuniform transient strides fall back per site. Persistent pointers are explicit arrays. `far::spans` and `is_far_kernel` route all five opcodes through the existing bounds guard, including each peer destination. No new VRAM allocations.

## Object and build

`bash build/hip.sh` runs the requested `hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -Isource -Isource/include ...` command. This ROCm installation emits an offload bundle, saved as `build/indep.bundle`; the script extracts the gfx906 ELF to `build/vj_hy41_indep_far.hsaco`. `/opt/rocm/llvm/bin/llvm-objdump -t -d` (symbols and disassembly), `llvm-readobj --notes` (resources), and `tools/vj_strict_gate.py` with explicit ABI set, 40 VGPR and 12,288 B LDS limits agree. See `build/{symbols,dis,notes,gate.log,abi}`. Every argument is a single by-value block at offset zero, wave64, workgroup 256.

| Symbol | Grid | Args B | VGPR | SGPR | LDS B | Function .text B | VGPR/SGPR spills | Private B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vj_hy41_far_store_indep` | M × 1 | 240 | 23 | 22 | 1600 | 3924 | 0/0 | 0 |
| `vj_hy41_far_pack_indep` | 2 × M | 88 | 16 | 56 | 0 | 3296 | 0/0 | 0 |
| `vj_hy41_stripe_scan_indep` | 60 × M | 152 | 40 | 74 | 11332 | 10236 | 0/0 | 0 |
| `vj_hy41_far_merge_indep` | M × 1 | 80 | 38 | 35 | 7236 | 4784 | 0/0 | 0 |
| `vj_hy41_far_gather_indep` | 64 × M | 144 | 37 | 42 | 0 | 1844 | 0/0 | 0 |

Combined `.text` including alignment: **24,572 B**. Zero LDS-direct dword loads, FLAT, flagged MUL32 or BFE64. Initial gather register pressure was reduced by unpacking two groups at a time; uniform screen scalars and bounded exact-score loads eliminated initial scan spills. Scan uses the same FP32 FMA order, screen cuts, compaction and cell format. At the maximum context, a rank has at most 87,382 candidates, at most six 256-tile batches per group. This allows 16-bit offsets and paired histogram counters. The final choice reuses that LDS; large ties use the existing global slices. Both choices use exact byte-radix ranking; local ties keep input order and merge ties use global pool ID. Merge polls all six cells via the original `fetch_cells`.

`bash build/engine.sh` compiled `build/engine.o`, `prompt.o` and `hsaco_gate.o` with GCC C++20 `-O1 -DHY41_WITH_PROMPT`, then linked `build/hy41_flash` using the pinned `tag-host-a1` support objects. The pinned **prompt** object lacked the Phase 0 raw MRI symbols; rebuilding it from this checkout resolved the initial link failure. Final log `build/engine.log`; engine left mode 0400 and never run. `bash build/gate.sh` rebuilds and runs the two gate tools. Hashes: `build/SHA256SUMS`.

## CPU proof

`bash build/emu.sh && build/test_indep_far` — compiled the actual scalar `vj_hy41_far.hip` and `vj_hy41_index.hip` with `VJ_HY41_STRIPE_INDEX` plus the new HIP translation unit under `-DHY41_EMU -ffp-contract=off`. The test uses the repository's wave/fiber emulator, with a thread-local Y coordinate (`build/parallel.h`) so all rows can run together. It constructs scalar descriptors, runs `rows_merge` with the switch off/on, and compares restored identical starting buffers by `memcmp`. All three emulated ranks send both peer packets before merge. This is kernel parity on synthetic data, not a token test or proof of hardware progress/peer visibility.

**90 batched launches vs 270 scalar launches; 226,883,160 bytes compared, zero differing bits.** Compared rings, affected key and screen, resets, packed records, full scan scratch and sync, local lists, peer boxes, selection including counts, status and gather regions. Independent nonuniform cache addresses, signed head weights, nonzero quantization errors, both inbox halves, tag 65535, all pool phases, and an all-tied 64K row with over 4,608 local survivors. Cases (`build/parity.log`):

| M | Format | Positions |
|---:|---|---|
| 2 | Q8 | 3075, 65538 |
| 3 | Q6 | 245763, 65539, 3072 |
| 4 | Q5 | 501763, 3073, 245761, 65539 |
| 2 | Q5 | 1048575, 2048 |
| 4 | Q8 | 190463, 190464, 190471, 190475 |
| 3 | Q5 | 3072, 65537, 245763 |

Bounds visits matched scalar extents for every active row. Negative checks covered a deliberately flipped output bit, rejected local/peer spans, malformed grid/size, aliasing, VA overflow, bad card/tag/own, mismatched shared inputs and nonuniform or undersized steps. `test_hy41_direct_plan` passed 1,080 cases across widths 0/2/4 with the new switch on; `test_hy41_far_one` passed 12,288 cases (`build/regression.log`). The full repository privacy audit exits 1 with **byte-identical output on unmodified HEAD**; the four changed files pass separately. The historical privacy baseline is absent in this clone. See `build/{audit,privacy,privacy.head,privacy.patch}.log`.

## Estimated savings, not measured

For the supplied C=4 Phase 0 trace the five sites account for about 5.27 ms of 24.76 ms. With compatible inputs they fall from 240 to 60 launches per card per decode step (180 fewer, 75%). At an assumed 2× effective speedup of these sites, the modeled saving is **2.64 ms** (22.13 ms total); at 3×, **3.51 ms** (21.25 ms total). Ideal 4× overlap would save 3.95 ms. These are scenarios, not a measured prediction: key traffic, gather bandwidth, synchronized group residency, peer waits, and the changed ranking implementation can limit scaling, especially at depth. No GPU, queue or device access was used.
