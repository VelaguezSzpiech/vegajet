# Lane 9B — offline gfx906 candidates

**Static limits PASS; HY41_EMU bitwise comparisons PASS.** No hardware execution. The C=2/C=3 time targets, cache-hit changes, and device numerical parity are not measured. `9b.patch` covers eight files; `git diff --no-index` used lane-local starting snapshots, and `git apply --check --whitespace=error` passed against them. Pair the new lane8 code object with the patched host launch and validation. The other six changed objects retain their launch geometries and kernel arguments.

## Code objects

`build/before/` contains baselines; `build/` contains candidates and matching `.meta` and `.isa` dumps. `build/SHA256SUMS` records all 24 ELF objects. HIP 6.4.43483 / AMD clang 19; `hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm --no-gpu-bundle-output -std=c++20 -I.` with the format and symbol defines in `build/compile.py`. The extra bundling switch emits a bare ELF rather than a Clang bundle. Each object was inspected with ROCm `llvm-readelf -n` and `llvm-objdump -h -d`. Counts below are before → after; `.text` and LDS are bytes, waits are static `s_waitcnt` instruction counts, not stall cycles. Names omit `vj_hy41_`.

| Kernel | VGPR | SGPR | LDS | s_waitcnt | .text | KA bytes |
|---|---:|---:|---:|---:|---:|---:|
| rows_lane8_m12 | 40→37 | 85→83 | 12288→4096 | 90→45 | 11060→5444 | 120 |
| gu_s64_m12_23 | 38→38 | 92→92 | 1024→1024 | 151→151 | 17872→17868 | 96 |
| gu_s64_m12_21 | 36→36 | 95→95 | 4096→4096 | 119→119 | 18156→18152 | 96 |
| down_rt_m12_23 | 38→38 | 104→104 | 1024→1024 | 98→98 | 9980→10012 | 72 |
| down_rt_m12_21 | 40→40 | 104→104 | 4096→4096 | 82→82 | 10616→10648 | 72 |
| rmc_win_wide | 40→40 | 93→89 | 12288→12288 | 229→232 | 22004→22132 | 144 |
| rmpi_sp_wide | 37→37 | 93→89 | 12288→12288 | 217→220 | 21216→21344 | 256 |
| gu_s64_m12_16 | 31→31 | 91→91 | 4096→4096 | 125→125 | 17364→17364 | 96 |
| gu_s64_m12_18 | 33→33 | 91→91 | 2048→2048 | 123→123 | 18096→18096 | 96 |
| gu_s64_m12_22 | 36→36 | 92→92 | 2752→2752 | 134→134 | 18404→18404 | 96 |
| gu_s64_m12_22_18 | 37→37 | 85→85 | 4800→4800 | 134→134 | 19368→19368 | 96 |
| down_rt_m12_18 | 38→38 | 104→104 | 2048→2048 | 77→77 | 10456→10456 | 72 |

All: wave64, zero SGPR/VGPR spills, zero private bytes, no flat/scratch operations, LDS-direct dword loads or `s_bfe_i64`. Argument metadata and sizes match before/after. Down's reserved s36..99 appear only in activation loads and dot2 instructions. The last five formats have identical disassembly before/after; only the profiled 21/23 paths were targeted.

## Dense mapping and order

The starting lane8 already fetched weights into VGPRs. Its 12 KiB LDS was a partial-sum mailbox, with one barrier per eight-row round, not per weight record. The replacement launches `(kDim/64) * ceil(M/4)` groups of 1024 threads. Adjacent groups share one 64-column weight tile; at kDim=3072 this gives **1,536 waves at M=8 and 2,304 at M=12**, vs 384 previously. `base.wg_end` still counts column groups. The host builds and validates the new grid; the shared 512-thread RMQ constant is unchanged. The out-of-scope dense ABI header's old lane8 launch comment no longer applies.

Each wave streams eight 16-byte chains with four weight vectors in flight and two banks of eight scalar activations per row. Adjacent waves compute the two 128-column subtrees of each 256-column block. Each byte FMA, scale multiply, later-plus-earlier tree join, and eight-block left fold from +0 stays in reference order. No LDS traffic or workgroup barriers in the projection. The final 4 KiB mailbox takes six barriers (one static barrier previously); the final overwrite uses only the owner's last-read slots. This is a trade for more concurrent work, not a claim that fewer total barriers execute. The last four waves own the four output rows; missing inputs alias row zero, with stores suppressed. Plain and SwiGLU paths keep their original ordering.

## PMC interpretation and changes

**The 2.2× GU estimate omits one projection.** With 69 experts, `6 chunks × (8 gate + 8 up) × tile_bytes` is the GU footprint per expert, while down uses `2 × 24 × tile_bytes`. Using the supplied 64 bytes per TCC miss:

| Path | Tile bytes | Unique weight bytes | Miss-equivalent bytes | Ratio |
|---|---:|---:|---:|---:|
| GU 23 | 8704 | 57,655,296 | 65,920,320 | 1.143× |
| GU 21 | 7040 | 46,632,960 | 53,870,912 | 1.155× |
| Down 23 | 8704 | 28,827,648 | 33,264,320 | 1.154× |
| Down 21 | 7040 | 23,316,480 | 27,178,304 | 1.166× |

These are aggregate miss equivalents, not isolated HBM weight reads. The counters cannot attribute evictions, establish the routed P histogram, or distinguish scratch traffic from repeated fetches. Both kernels already share decoded weights for up to four rows. Each expert issues `ceil(P/4)` passes over its tile; later passes may hit cache. At M=8 GU scratch is 3 MiB and `u` payload is 48 KiB. GU launches 12,288 waves because the grid reserves 128 expert slots; only 69×48×2 = 6,624 waves pass the expert guard at D=69. No bank padding was added.

- **GU 23/21:** preserve expert-major scheduling and expert skew, but the six consecutive groups now produce all chunks for the same output tile instead of rotating the tile by chunk. Their dispatch span shrinks from up to 48 groups to six, with the aim of keeping partials hot until the last-arrival fold. Both waves still share the same scalar `u` chunk. No change to partial addressing, counters, release/acquire or epilogue arithmetic.
- **Down 23/21:** preserve 60×12 waves. Four waves per group now read the same expert/block's `x` and boost data for four adjacent output tiles; three such quartets cover separate 240-task stripes. Advancing by 720 still visits the next 15-expert batch. The mapping was exhaustively checked as a permutation for D=1..192. The two arrivals per expert/tile, dot2 banks and reduction tree are unchanged. Potential tradeoff: more correlated wave lifetimes for heavily shared experts.
- **Streaming policy:** terminal P=1,2,3 payload-plane loads use raw MUBUF policy 3 for GU and `__builtin_nontemporal_load` for down. ISA confirms `glc slc` on 40/30 static GU loads and 24/18 down loads for 23/21 respectively. P=4 may precede another pass and keeps the normal policy. No changes to header, codebook, activation, partial or synchronization cache policy. Hints do not establish that L2 evictions decrease. Neither kernel removes the P>4 passes.
- **Window/sparse attention:** `gate_role_512` already reuses each record across all K rows of one slot. Before, successive slots' matching groups were separated by a full grid X. A pair of gate tiles is 417,792 bytes, while 44 tiles total 9,191,424 bytes. The new mapping uses `linear=x+y*gx`, logical `g=linear/C`, `s=linear%C`, putting corresponding groups together across slots. Different `skip` values may offset their weights. Row plans, per-slot padding, scalar sub choice, single-query `independent_core`, and last-arrival arithmetic are unchanged. Sparse KV is already a coalesced 64-bit load per lane; window uses consecutive halfwords. No double-Q, KV repacking or manual wait removal. Both objects add three static waits; interleaving also changes core locality, so the net effect requires A/B.
- The disjoint scope excludes `vj_hy41_wide_attn.hiph`, so both entry points share the interleaved dispatcher in the window `.hip` and retain the existing gate/core helpers. Using HIP `gridDim` in an initial build added 256 hidden KA bytes and spilled one window VGPR. The retained build reads the HSA dispatch packet `grid_size_x/y` at offsets 12/16 with the fixed (512,1,1) block. ISA shows the scalar load at `0xc` and X shift by nine. The CPU test supplies dimensions directly, so the hardware packet path is static-only evidence.

## CPU verification

`build/verify.sh` uses `g++ -std=c++20 -O2 -ffp-contract=off -DHY41_EMU -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie`, halt-on-error for both sanitizers. All final exits 0, no sanitizer findings.

| Executable / log under `build/` | Coverage and result |
|---|---|
| `test_hy41_dense_m12_rows` / `dense.log` | M=1..12, 2,159,520 bitwise comparisons across four kernels, 0 ULP. Lane8 adds two groups per segment, both modes, negative-zero subtrees, extra group and padding guards. |
| `test_hy41_gu_s64_m12` / `gu.log` | Combined GU 23/23 + down 23, 67,492,584 bytes, zero differing bits. |
| `test_hy41_down_rt_m12` / `down.log` | Combined GU 21/21 + down 21, 67,492,584 bytes, zero differing bits. |
| `test_hy41_wide_attn` / `attn.log` | 15 window/sparse cases C=1..4 including uneven lengths, skip, wrap, partials, guard data, done resets and full card shares. 0 ULP. |

The named standalone MoE source files do not exist in this checkout. Both executables compile the existing `tests/test_hy41_moe_m12.cpp` with `-fno-strict-aliasing` and matching `GF/UF/DF` defines, using `python3 -B tests/hy41_m12_down_ref.py > ../build/hy41_m12_down_ref.inc` from `source/`. Each checks M=1..12, mixed, disjoint and fully shared routes, GU partials, activation, packed X, boost, down partials, output and padding against the older kernels. An exploratory all-skipped sparse gate case was rejected by the reference planner (`!gate_tiles`); the final heterogeneous-skip case leaves at least one tile per slot. No all-skipped parity claim.
