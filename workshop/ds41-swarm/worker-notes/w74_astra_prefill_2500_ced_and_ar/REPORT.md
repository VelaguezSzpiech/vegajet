# W74 — gfx906 DS4.1 prefill candidates

**Offline only.** Both drop-in code objects pass the repository strict gate at 64 VGPR. CPU source emulation matched the original MLA and the mathematical Q8 reference. The two-part BAR0 patch passed a CPU staging and reduction test. There is **no GPU parity or tok/s measurement** here; 1,500–3,000+ tok/s is a target, not a result.

**Most important integration finding:** the checked `core/vm_lower_ds41.cpp` sets `fast_prefill_mla`, and `core/fast_prefill_engine.cpp` resolves the symbol, but I found no consumption of that attribute or call to `make_flash_mla_launch` / `make_mla_launch` in `core/vm_engine.cpp`. In contrast, the engine calls `prefill_stage::make_q8_launch`. Merely swapping MLA may therefore buy **zero** end-to-end speedup. Confirm actual dispatch counts before attributing a bottleneck to this HSACO. If absent, the next integration is a batched query/list producer and an op-major FlashDesc submission with causal window snapshots, selected IDs, sink/RoPE and output strides; replacing per-token attention without preserving cache lifetime is unsafe. This submission does not change attention scheduling.

## Deliverables and verification

- `vj_mla_flash_prefill.hsaco`, `vj_prefill_gemm_q8.hsaco`, three-column `SHA256SUMS` (merge these two entries, don't replace the full runtime manifest).
- `ops/kernels/*.hip` and `kernels.patch`; `core/vm_engine.cpp` and **`ar512_after_w72.patch`** relative to W72 `work/core/vm_engine.cpp`. The repo working tree already contained W72 changes at inspection; both `git apply --check` calls passed there. On clean `df41fc7`, apply W72 first for the AR patch. Use its M≤512 MoE object too.
- `bash verify.sh` from this directory rebuilds via TheRock 7.12 hipcc gfx906 `-O3 -fuse-cuid=none -mllvm -disable-machine-licm`, disassembles, runs `vj_strict_gate.py --max-vgpr 64 --gate-bin-dir ../repo/build-gpu`, checks metadata, compiles CPU tests and syntax-checks the staged engine. `verify.log`, `*.gate`, `*.s`, `*.notes`, `oracle.log`, `ar.log`, `privacy.log` record evidence. Repo privacy audit passed. No edits to the repo.

| entry | VGPR | SGPR | LDS bytes | text bytes | last next-panel VM load → wait, intervening ISA lines |
|---|---:|---:|---:|---:|---:|
| MLA |54|59|16416|7776| – |
| Q8 32×64 |58|56|3840|3512|276|
| Q8 64×64 |62|56|5120|3284|249|
| Q8 32×64 h16 |60|56|3968|3756|334|
| Q8 64×64 h16 |63|56|5376|3564|306|

All five: wave64, 0 scratch, 0 VGPR/SGPR spills, 0 FLAT, 0 `s_bfe_i64`, explicit argument and hidden layouts matched shipped objects (`hidden_block_count_x` = 24). Whole `.text` 7,776 / 14,316 bytes. Static LDS must come from the **new** ELF; the unused `kPreLdsBytes` constant in the old MLA header describes 8,192 B, not the new kernel. Invalidate cached kernel objects and prebaked dispatches when swapping; don't reuse an old AQL group-segment size.

## Flash-MLA

The existing `(ceil(M/8),heads)` grid is enough. Transpose the wave and low three WG-y bits within a complete 8×8 query/head square: `m=8*bx+(by&7)`, `h=(by&~7)+wave`. One WG sees one list. A dead query exits as a whole WG. Leftover heads use the original query-per-wave assignment and private C loop. Every W producer participates even if its own query is dead. No cross-WG handoff or ABI change.

Each wave produces one of eight rows with the existing `load_cmp8` or `load_win8`. FP32 `rows[row][component][lane]` gives unit-stride lanes and four `ds_read2st64_b32` pairs per consumer. Separate validity bits skip negative IDs and incomplete tiles. Two WG barriers protect publication and reuse. No FP16 requantization, change to lane dimension order, softmax recurrence, reduction tree, mask, sink, inverse RoPE or quantization. Window decoding is shared across heads instead of queries. A full eight-head group consumes **one** C decode per valid query/list position instead of eight (512 IDs: 512 vs 4096 wave decodes). The consumer loop has 56 static VALU at `0x223c..0x2408`; producer, LDS, barriers and control are extra. This is not an 8× speedup prediction. Very sparse lists, small head counts and short prompts may not benefit.

`oracle.cpp` runs actual baseline and staged HIP bodies on CPU with cooperative work-item contexts, wave shuffles, WG barriers, MUBUF shims and host `expf`. Exact E4M3 codes **and** E8M0 scales for `(M,H,span,C)` = `(9,11,13,17)`, `(3,16,8,0)`, `(1,8,136,512)`, `(8,24,9,8)`, including holes, masked queries, tails and sink on/off. A flipped output byte is detected. CPU math and scheduling aren't an ISA simulator.

## Q8

One 32-code LDS panel (pitch nine dwords) and next panel in registers. Prime once; publish current, synchronize, issue W/X plus both scales for the next block, do current dots and ordered FP32 combines, synchronize before reuse. The drain uses the exclusive MUBUF bound as a masked offset. Every entry has **128 `v_dot4` between the final lookahead load and first `vmcnt`**. The first prime is still exposed. BT32 does two 2×4 dot groups to fit the register budget. Costs: extra W LDS reads at BT32, duplicated scale fetches and two barriers per 32 rather than per 64 codes. Prefer benchmarking BT64 for large M. Static overlap does not guarantee improvement.

**Correctness change:** shipped code includes `wsub*DWW*4` and `xsub*16` in both base and `koff`, but masks only `koff`. For example at K=64 X slices start at 0,32,64,96 instead of 0,16,32,48; later slices can read beyond the final row. New code applies the suboffset once. Compare to the scalar formula / serial decode, **not** to the broken address stream. `oracle.cpp` executes the staged code against independently indexed scalar signed dots and `fmaf` for 32 combinations (both BT, plain/H16, FP16/BF16 weights, K=32/64/96/256), M=BT+1, N=67, padded strides. All FP32 output bits, padding and synthetic row argmax IDs match. Flipped-bit control detected. No real checkpoint token parity claimed.

## M=512 grouped MoE AR

Opt-in `VJ_DS41_FAST_PREFILL=1`, `VJ_DS41_PREFILL_M=512`, `VEGAJET_DS41_VERIFY=0` on W72's unpaired K7-only TP3 plan, drows=5120. Default stays 256. Selector tests a 256-token RX pitch but budgets the **full** M for the arena, including W72 headroom. No relaxation for mixed, verify or paired plans. The MoE and CSR still run once at M=512. Only the in-place FP32 `fo` collective splits.

- Use the two already allocated 128-byte descriptors at `va` and `va+128`, separate uploads and matching packet VA/kernargs. Second FP32 pointer offset = 256×5120×4 = 5,242,880 B. No RX base adjustment. Two 256-token halves, or 256 plus a short tail. FP16 RX including both epoch banks = 256×5120×3×2×2 = **15,728,640 B (15 MiB)**, 1 MiB spare; unsplit would need 30 MiB.
- `reserved[1]` stays 1,310,720 floats for **both** halves. Setting it to tail length can alias the preceding bank. `rows` uses actual count. 32,768 floats/tile, 40 tiles/full half, ≤40 on tail, 256 threads/WG. Consecutive shared epochs `max+1,max+2`, stream 0, no wrap near 2²⁹. Keep existing SYSTEM collective, flag ordering, timeout, RX and ≤64 guards. Entry already flushes; flush after the pair to isolate a following different pitch. This extra host wait has a cost. No inter-half host wait or flag reset. Existing AQL slicing retained.
- `ar_test.cpp` compiles the actual staged descriptor fragment and guard in a mock and runs repo CPU `ar_push_tile/post_flags/wait_tile/reduce_tile` with both banks pushed before either reduction. M=257/400/511/512 matched all three rank outputs bitwise; undersized RX (one byte short) and reset-threshold epoch refused. Host wire truncates normal halves, device rounds RN; test reference follows the host wire. This validates segmentation, not PCIe coherence. Full engine syntax passed; no production arena run or live rank test here.

## Hardware-owner acceptance order

1. Verify hashes, kernel metadata and actual per-symbol dispatch counts. Compare C-list/window snapshots, output planes and status against baseline MLA. For Q8 compare the serial formula and real next-token IDs/logits, including tails and h16.
2. Test M=256, 257, 511, 512 then decode immediately; inspect both epochs, sticky status, descriptor pitch and all ranks. Validate full plan arena and AQL counts before long runs.
3. A/B one change at a time at 4K/32K/128K uncached, same prompt/clock/plan. Report prompt-only elapsed time, generated token agreement, and time in actual attention, MoE, Q8 and collectives. W71's weight-streaming ceilings aren't end-to-end predictions.
