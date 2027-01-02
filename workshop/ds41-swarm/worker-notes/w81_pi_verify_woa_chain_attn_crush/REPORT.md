# W81 Verify Bucket Crush — `vj_woa_w4_verify_v3`, `vj_verify_macro_chain`, `vj_verify_macro_attn`

**Scope and offline compliance.** This worker ran strictly offline (CPU + `hipcc`/clang TheRock 7.12 for `gfx906` + `llvm-objdump` + `g++` + Python). It never opened `/dev/kfd`, never invoked `gpuq`, never touched GPU/BIOS tooling, and never modified `/srv/dev-bulk/vj-ds41-swarm/repo` (staged copies only; the patch was checked with `git apply --check`). The **only** silicon numbers below are the supplied live `task-1800` `VERIFY_MRI` measurements (`M=6`, 3× MI50 gfx906, 715 GB/s empirical HBM2, and `M=4 pos=93`). Every AFTER time is an **offline projection** from the measured geometry, ISA, byte traffic and CPU parity — not a GPU measurement.

Live baseline bucket (`40L`): `vj_woa_w4_verify_v3` **2.030 ms** (`50.7 µs/call` at M=6; `1.509 ms` at M=4), `vj_verify_macro_chain` **1.684 ms** (`42.1 µs/call` at both M=4/M=6), `vj_verify_macro_attn` **1.533 ms** at M=6/`pos=33` (`38.3 µs/call`), jumping to **2.286 ms** at M=4/`pos=93` (`57.2 µs/call`); total **5.247 ms** (M=6) / **5.407 ms** (M=4).

## Deliverables in this directory

- `REPORT.md` (this file)
- `verify_woa_chain_attn_crush.patch` — 7 files (4 kernels, 1 updated CPU test, 1 new CPU test, `CMakeLists.txt` test registration), `git apply --check` **rc=0** against the live repo working tree (see `logs/patch_check.log`)
- `hsaco/` updated objects + three-column `hsaco/SHA256SUMS` (`<sha256> <bytes> <name>`)
- `logs/` — `gate_baseline.log`, `gate_final.log`, `audit_final.log`, `cpu_parity_final.log`, `isa_metrics_before_after.json`, `patch_check.log`, `kernarg_map.txt`, empty `build_*.err` (no compiler warnings)
- `work/` — staged source tree used to build/test (read-only reference; not a repo change)

| Object (`hsaco/`) | Bytes | SHA-256 |
|---|---:|---|
| `vj_ds41_verify_woa_v3.hsaco` | 17064 | `94c2b00712a1e067088ff0e04b84bd266b8e05a3cdad422929b8eaa1a1dcb5ec` |
| `vj_ds41_verify_woa_v3_m12.hsaco` | 12680 | `e6a06a366e3020275f5d150a8077024999e71f7e642ef124898f4196709b701f` |
| `vj_ds41_verify_macro_chain.hsaco` | 17544 | `f11530665850042c33ca2bd2285faf1293bbc4d43edc7672dfe147d5ae6da239` |
| `vj_ds41_verify_macro_attn.hsaco` | 14600 | `057004cad6074a7c98e65129a365690e75a6a1ea440eda20c5f5474264592326` |
| `vj_ds41_verify_csa_attn_m.hsaco` | 9904 | `98320e4bbb9bef749d557185ad83ef9807c199a1df9b8fb736f97b51e51caf86` |
| `vj_ds41_verify_csa_splitkv_m.hsaco` | 23096 | `fc5a140422806f6bdbd2908d12d8dcf68932cfe11ce049384cc4db98e9cde33f` |

`csa_attn_m` and `csa_splitkv_m` are emitted because the shared header `ops/kernels/vj_ds41_verify_csa_attn_m.hiph` is rebuilt into them; both still gate PASS. `vj_ds41_verify_macro_reduce.hsaco` is byte-identical to the repo baseline (`96cfeed6…`) and is not changed. All objects were compiled with the exact manifest invocation (`hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I <repo>`, `-DVJ_VERIFY_M12 -mllvm -disable-machine-licm` for `woa_v3_m12`, `-DVJ_DS41_CSA_PART=5/6` for the CSA verify objects), and reproducing the baseline sources gives byte-identical baseline hashes (`7ba2d5dc…`, `0e58c77f…`, `b5d54b39…`), so the BEFORE/AFTER comparison uses the exact same toolchain.

---

## 1. BEFORE → AFTER ISA / occupancy summary

Exact metadata and diagnostic audit values (`logs/isa_metrics_before_after.json`, `logs/gate_final.log`, `logs/audit_final.log`):

| Kernel (40L, rank0 24-head geometry) | Phase | VGPR | SGPR | LDS (B) | Spills | FLAT | TEXT (B) | Static INS | VLD / X4 | VM waits | x4/wait | LDmin / LDavg | Barriers | waves/SIMD (VGPR) | WGs/CU (min VGPR,LDS) | Grid WGs in 1 round (60 CU) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vj_woa_w4_verify_v3` | BEFORE | 36 | 59 | 0 | 0 | 0 | 3,176 | 617 | 20 / 13 | 7 | 1.86 | 5 / 11.2 | 0 | 7 | 7 | 420 |
| `vj_woa_w4_verify_v3` | **AFTER** | **40** | 71 | 15,360 | **0** | 0 | 10,372 | 1,868 | 40 / 25 | 13 | 1.92 | 4 / 26.8 | 4 | 6 | **4** (LDS) | 240 |
| `vj_verify_macro_chain` | BEFORE | 40 | 57 | 10,560 | 0 | 0 | 14,288 | 2,551 | 25 / 9 | 21 | 0.43 | 2 / 5.7 | 5 | 6 | 6 | 360 |
| `vj_verify_macro_chain` | **AFTER** | **32** | 57 | **5,568** | **0** | 0 | 13,744 | 2,435 | 27 / 10 | 20 | 0.50 | 2 / 28.4 | 5 | **8** | **8** | **480** |
| `vj_verify_macro_attn` | BEFORE | 40 | 55 | 10,356 | 0 | 0 | 6,100 | 1,219 | 7 / 2 | 7 | 0.29 | 4 / 5.4 | 3 | 6 | 6 | 360 |
| `vj_verify_macro_attn` | **AFTER** | **40** | 58 | **8,244** | **0** | 0 | 10,296 | 2,084 | 23 / 2 | 15 | 0.13 | 2 / 10.3 | 4 | 6 | 6 | 360 |
| `vj_ds41_verify_csa_attn_m` | BEFORE | 40 | 54 | 12,404 | 0 | 0 | 5,100 | 1,021 | 9 / 2 | 8 | 0.25 | 3 / 4.7 | 3 | 6 | 5 | 300 |
| `vj_ds41_verify_csa_attn_m` | **AFTER** | 39 | 54 | 9,268 | 0 | 0 | 5,296 | 1,066 | 10 / 2 | 9 | 0.22 | 2 / 8.1 | 4 | 6 | 6 | 360 |
| `vj_ds41_verify_csa_splitkv_m` | BEFORE | 38 | 50 | 10,288 | 0 | 0 | 3,768 | 823 | 8 / 2 | 8 | 0.25 | 2 / 3.3 | 4 | 6 | 6 | 360 |
| `vj_ds41_verify_csa_splitkv_m` | **AFTER** | 39 | 50 | 9,264 | 0 | 0 | 4,040 | 876 | 8 / 2 | 8 | 0.25 | 2 / 4.9 | 4 | 6 | 6 | 360 |

All six new objects pass the strict gate with `--max-vgpr 40 --kernarg-map logs/kernarg_map.txt` (and banned-inline-asm source scan on the four modified sources): **0 spills, 0 FLAT, 0 `s_bfe_i64`, wavefront 64, `.text` < 24,576 B**. Note the audit `low_x4_per_wait` advisory is diagnostic only; the woa `x4/wait` ratio is unchanged-to-better while the VMEM load count per thread collapses (see §2). Baseline `woa_v3` used 36 VGPR (`7 waves/SIMD`); the AFTER path deliberately spends 15,360 B LDS (4 WGs/CU, 240 WG single-round capacity) to remove an 8× activation L2-traffic amplification and all per-token global load waits. `macro_chain` moves the opposite direction: 40→32 VGPR and 10,560→5,568 B LDS so its 384+side WGs fit **one** 480-WG round instead of two 360-WG rounds.

---

## 2. `vj_woa_w4_verify_v3` — 2.030 ms (`50.7 µs/call` M=6)

**Live geometry and true weight bytes.** Rank0 (24/16/24 sharding) has `groups = 3`, `rows = 1024` per group, `dg = 4096` columns ⇒ `nb = dg/32 = 128` 32-element blocks per row; launch grid = `((1024+7)/8) × 3 = 128 × 3 = 384` WGs × 256 threads (4 waves of 64 lanes). The W4 image consumed by the kernel is `3·1024·128·(16 B codes + 2 B fp16 scale) = 7,078,656 B ≈ 6.75 MiB` per launch, `283.1 MB` over 40 layers ⇒ **HBM2 floor 9.9 µs/call = 0.396 ms/40L** (the prompt’s `22.4 MB/rank`/`895 MB` is the equivalent pre-quantisation BF16 size, 25.17 MB/rank at rank0 / 22.37 MB average). Baseline measured `2.030 ms` therefore ran at ~139 GB/s effective weight bandwidth (19% of 715 GB/s).

**Root cause (ISA evidence).** Baseline `vj_woa_w4_verify_v3` used 36 VGPR / 59 SGPR / 0 LDS (`7 waves/SIMD`, 420-WG capacity) but re-read the packed Q8 activation record (3 global loads: `lo` b128, `hi` b128, `meta` b64 = 40 live B) from L2 for **every** `(row, block, token)` inside the wave’s serialized token loop. Per thread: 2 rows × 2 K-blocks × 6 tokens = 24 token-blocks × 3 loads = **72 VMEM loads/thread**, `960 B/thread`, `240 KiB` per WG, **92.2 MB of activation traffic per launch** (8× the weight image). The disassembly shows `s_waitcnt vmcnt(2/1/0)` splitting every token’s three loads with `sched_barrier(0)`/`asm memory` between tokens (`LDavg = 11.2` instructions), plus runtime `if (t >= g.m)` branches/exec-mask save-restore and phi copies around every token, and an 8-deep dependent `v_dot4_i32_i8` chain per token. At 384 WGs the GPU was simply stalling on serialized L2 activation load-use waits (92 MB / 50.7 µs ≈ 1.8 TB/s, i.e. the activation stream saturated the L2 path, not HBM).

**Implemented path** (`ops/kernels/vj_ds41_verify_woa_v3.hip`, `#ifndef VJ_VERIFY_M12` so the M=12 object is untouched):
- `nb == 128 && m <= 6` dispatches to `woa_body128`: one 64-block K chunk (`blocks 0..63`, then `64..127`) of the six-token Q8 activation image is staged **once per work-group** into a 15,360 B SoA LDS tile (`uint4 lo[6][64]`, `uint4 hi[6][64]`, `uint2 meta[6][64]`), shared by all four waves and both row passes (8 rows/WG). Tiles are written cooperatively (`tid < 192` for it=0, `tid < 128` for it=1) with token-0 replication for `t >= m` (safe address, never stored). The same `((rows+7)/8, groups)` grid, wave→row mapping and `WoAArgs` ABI are preserved.
- Both rows’ weight blocks (`ld_b128<3>`) and fp16 scales (`ld_b16<3>`) are issued **before** the staging barrier, so the barrier drains the full 2-row HBM burst together with the staging loads. Inner loops read only LDS via constant immediate offsets (`ds_read_b128` / `ds_read_b64`), eliminating all 72 global activation loads per thread (now 6–12 staging loads/thread, 120 B average) and all per-token wait chains.
- The 8-deep `v_dot4_i32_i8` chain is split into two independent 4-deep chains summed as `uint32` (modulo-2^32 integer addition is associative ⇒ bit-identical to the baseline `dot_q4_bias` chain, and verified by ASM inspection: two interleaved `v_dot4` dependency chains).
- The `meta` LDS read is ordered after the dot chain with an empty inline-asm value dependency (`asm volatile("" : "v"(mdep) : "v"(d))`, **no instruction emitted**, permitted by the gate) so the four Q8 code registers die before the meta values are loaded; this removed the remaining spills at 40 VGPR.
- All six token slots run unconditionally (compile-time unrolled) — the per-token `if (t >= g.m)` branch, exec-mask save/restore and phi copies disappear; rows `t >= m` are simply never stored. Epilogue batches the six reductions per row (`xor32` shfl → `ds_swizzle` 16/8/4 → quad DPP xor2/1, exact baseline tree/operand order) and emits all tokens from one `lane == 0` branch with the exact fp32 / BF16-RNE store formula.
- Generic 64-lane path (`compute_woa_generic`) is kept verbatim for every other `dg` and for `M=7..12` in the M12 object.

**Bit-exact CPU parity** (`logs/cpu_parity_final.log`, test `tests/test_ds41_verify_woa_v3_fast_cpu.cpp`): an independent transliteration of the baseline 64-lane kernel is compared bit-for-bit against the fast-path replay (same staging/tile map, both-row order, `dot_split`, `fmaf(d-sum, sc*xs, acc/0)`, exact reduction tree and store) with `-ffp-contract=off`. 11 cases pass with **0 mismatches / 0 tail-stride coverage diffs** — live `M=6 rows=1024 g=3 fp32/bf16` (18,478/18,494 elements), live `M=4 rows=1024 g=3 fp32/bf16`, `M=5`, `M=3`, `M=2`, ragged `rows=37/1/1023`, tail WG `rows=1025`, plus 2 negative controls detected (reversed reduction order 261 mism; one-bit activation flip 59 mism). Existing `test_ds41_verify_woa_v4_cpu.cpp` also still passes (v4 == baseline v3 reference; 4/4 negative controls).

**Offline projection.** Per-launch activation L2 traffic drops 8× (`240 KiB/WG → 30 KiB/WG`, `92.2 MB → 11.8 MB`), per-thread global loads drop 72→6–12, and inner loop is LDS+dots with two 4-deep integer dot chains. Using the measured baseline L2 effective rate (~1.8 TB/s) for the remaining 11.8 MB plus 7.08 MB HBM weights (9.9 µs floor) and issue-bound estimate ~640 instr/thread × 1536 waves / (240 SIMD × ~2.5 cyc/wave-instr at 1.14 GHz) ≈ 9–10 µs, the projected runtime is **~13–19 µs/call ⇒ 0.52–0.76 ms/40L** at both M=6 and M=4 (M=4 computes the same six unrolled slots and reuses the same bytes) — **savings ~1.3–1.5 ms at M=6, ~0.75–1.0 ms at M=4**. The explicit trade-off is occupancy (`7→4 WGs/CU` because of 15,360 B LDS), accepted against the measured 8× L2-traffic and wait collapse; if the coordinator wants a 6-WG/CU variant, the 32-block/32-lane tile was prototyped and rejected because its 12 token accumulators plus 8 unpacked weight words forced VGPR spills at the ≤40 cap.

---

## 3. `vj_verify_macro_chain` — 1.684 ms (`42.1 µs/call` M=4 and M=6)

**Live geometry.** Rank0 Q-B projection: `rows_a = 24·512 = 12288` rows, `cols = 1280` (40 blocks of 32) ⇒ query WGs = `rows_a/32 = 384`, plus `M·(rope.n-1)` side WGs (rope/ring tasks, no shared memory). Weight image = `12288·40·18 B = 8,847,360 B ≈ 8.44 MiB` per launch ⇒ `353.9 MB/40L`, **HBM floor 12.4 µs/call = 0.495 ms/40L**. Baseline measured `42.1 µs/call` = ~210 GB/s effective (29% of roof), identical at M=4 and M=6 (weight/load-latency bound).

**Root cause (ISA evidence).** Baseline `vj_verify_macro_chain` = 40 VGPR / 57 SGPR / 10,560 B LDS (`6 waves/SIMD`, 6 WGs/CU ⇒ 360-WG capacity for 384+side WGs ⇒ **two dispatch rounds**), `.text 14,288 B`, audit `INS 2551, VMWAIT 21, x4/wait 0.43, LDavg 5.7`. The fast path (`fast_ok`: M≤6, `cols%256==0`, `cols/32≤40`) prefetched all five weight blocks into 25 live VGPRs, then emitted a branchy unrolled 6-token body whose scheduling-link asm forced every token’s LDS address to be recomputed (`v_mad_u64_u32` / `v_lshl` per token per depth) and phi-moved prefetched blocks; the baseline disassembly showed serialized `s_waitcnt vmcnt(1)/(0)` interleaved inside the prefetch sequence and 12-token `consume<12>` unrolled code in the M12 path. The 4-deep `v_dot8_i32_i4` chain per token was a single dependency chain.

**Implemented changes** (`ops/kernels/vj_ds41_verify_macro_chain.hip`, `ops/kernels/vj_ds41_verify_macro_chain6.hpp`):
- Added `ChainShared` union in the kernel entry (the two projection paths are mutually exclusive per WG and `side()` uses no shared): `vjmacro6::Image` (4800 B) + `out6[6][32]` (768 B) overlay with `vjdensev3::StageStorage<12,8>` (3456 B) + `out12[12][32]` (1536 B) ⇒ **LDS 10,560 → 5,568 B** (≤ 8 KiB). `query()`/`query6()` now receive the shared union by reference.
- Replaced the `prefetch`/`lane_dots` pair with `vjmacro6::compute_rows`: for the model shape `nb == 40` (`cols = 1280`) `compute40` is a **branch-free 2-deep software-pipelined weight rotation** — two `TrunkBlock`s live; after each 6-token block is consumed the second block is issued one stage ahead (empty memory-clobber ordering keeps exactly two weight blocks live), fitting 32 VGPR. Other `fast_ok` depths (`cols = 1024/256` in tests) use a compact runtime depth loop.
- The 4-deep `v_dot8` chain is split into two independent 2-deep integer chains and added as `uint32` (same mod-2^32 result as baseline `consume`).
- Token loop is a plain `#pragma unroll` over the six slots with compile-time `Image` indexing, so every token’s `ds_read_b128`/`ds_read2_b32` uses immediate offsets from one base register (no per-token address arithmetic, no scheduler-link `v_mov` chains). Stage is unchanged (1× 16 B + 1× 4 B per active thread).
- The M=7..12 `query()` path gets a local `consume12_q` identical to `vjdensev3::consume<12,kW4A4>` arithmetic with per-token memory clobbers so the 12 token LDS reads are not hoisted into 48 live registers; the whole kernel compiles at **32 VGPR, 0 spills**.
- Kernel attributes: `__launch_bounds__(256, 8)`, `__attribute__((amdgpu_num_vgpr(32)))`.

**Gate results.** 32 VGPR / 57 SGPR / 5,568 B LDS / 0 scratch / 0 FLAT / `.text 13,744 B` — PASS. Occupancy: `floor(256/32)=8 waves/SIMD` and LDS 5,568 B ⇒ `8 WGs/CU`, **480-WG single-round capacity** (grid ≈384+12/18 ≤ 426 ⇒ one round instead of baseline two). Audit: `INS 2551→2435`, `VMWAIT 21→20`, `x4/wait 0.43→0.50`, `LDavg 5.7→28.4` (weight loads issued 2-deep with longer load-use distance), barriers 5 (unchanged).

**CPU bit-exact parity** (`logs/cpu_parity_final.log`): `tests/test_ds41_verify_macro_chain6_cpu.cpp` (updated to call `compute_rows`) compares every reduced `(token,row)` output bit-for-bit against the M12 `consume<12,kW4A4>` reference: **0/73728, 0/10240, 0/8192, 0/6144, 0/4096, 0/2048 mismatches** for M=6..1 live `rows=12288 cols=1280`, plus `cols=1024` and `cols=256` shapes; negative control (swap first two K blocks in one lane) detected 73/3072. `test_ds41_verify_macro_fuse_cpu` also passes (host chain/WoA/GU folding exact, M=8..12 macro replay exact with one-bit controls rejected).

**Offline projection.**With one dispatch round (both 384+side WGs resident instead of 360+tail), 2-deep weight streaming that actually overlaps HBM latency across the 6-token block, split `v_dot8` chains, immediate-offset LDS reads and 8 waves/SIMD latency hiding, the 8.85 MB weight stream should approach the 12.4 µs HBM floor; issue estimate ~400 instr/thread × 1536 waves / (240 SIMD × ~2.5 cyc) ≈ 5.7 µs is well below the memory floor. Projected **~15–21 µs/call ⇒ 0.60–0.84 ms/40L** at both M=4 and M=6 — **savings ~0.85–1.08 ms**.

---

## 4. `vj_verify_macro_attn` — 1.533 ms M=6 (`pos=33`, 38.3 µs) / 2.286 ms M=4 (`pos=93`, 57.2 µs)

**Live geometry.** Grid `(local_heads, 1, M)` = **24×1×M WGs** of 256 threads (4 waves/WG; rank0 has 24 heads under 24/16/24 sharding). So M=6: 144 WGs (576 waves), M=4: 96 WGs (384 waves) — only 1.6–2.4 waves/SIMD of total parallelism, so the kernel is **per-row serial-latency bound**, not occupancy-limited. Per WG rows: `pos=93, M=4`: `active_lo=34` ⇒ 94 window rows + `min(n_sel, cv)=47` compressed rows (`ratio=2`, `cv=(93+1)/2=47`) = **141 rows** split across 4 waves (≈35 rows/wave, the 1.6× jump vs `pos=33`). `pos=33, M=6`: 34 window + 17 compressed = 51 rows/WG (≈12.75 rows/wave). That matches the live 57.2 µs vs 38.3 µs ratio once the per-WG prologue/epilogue is included.

**Root cause (ISA evidence).** Baseline `vj_verify_macro_attn` = 40 VGPR / 55 SGPR / 10,356 LDS / 0 spills, `.text 6,100 B`, static INS 1,219. Each row ran a strictly serial chain: two 64-bit/8-bit global loads (`global_load_dwordx2` + `global_load_ubyte`, `vmcnt(1)`/`vmcnt(0)` wait before use), 8 byte extractions (`v_lshlrev_b32_sdwa`) + 9 LDS LUT reads (window `e4` + `win_sc`) or for compressed rows **~16 nibble-extract ALU + 8 `ds_read_b32` E2M1 LUT + ~7 ALU/cvt E4M3 block-scale decode**; 8 sequential `v_fma/v_fmac` dot; `csa_ultra_sum64` = 3 dependent `ds_swizzle` + 2 quad DPP + 1 `ds_bpermute` each with `s_waitcnt lgkmcnt(0)`; then an `s>m` branch with 8 FMA + phi-copy moves. Every row paid a full exposed global-load round trip followed by LDS/reduction waits, with no second row in flight to overlap them.

**Implemented changes** (`ops/kernels/vj_ds41_verify_csa_attn_m.hiph`, shared by macro and the non-macro verify variants; the M12 `macro_reduce` function does not instantiate this body and its object is byte-identical):
- **LDS overlay union** (`LdsUnion`): loop-time `lut4[256]`, `e2pair[256]` (`float2`), `e4sc[256]`, `win_sc[256]`, `q0s[64]`, `q1s[64]` (`float4` pairs) plus `sel[512]` (only `!VJ_MACRO_WOA`) overlay the post-loop merge planes `partial[4][256]` / `split_lds[4*512]` behind one unconditional retirement `__syncthreads()` (replacing the Split-only barrier). Macro LDS **10,356 → 8,244 B**; non-macro `csa_attn_m` 12,404 → 9,268 B and `splitkv_m` 10,288 → 9,264 B (all < 16 KiB).
- **Q staged once in LDS** (`q0s/q1s`, 2048 B): all four waves of a WG are the same `(head, token)`, so Q is stored once by wave 0 in the prologue and read per-score in two `float4` halves. Empty-asm index dependencies (`asm volatile("" : "+v"(qi) : "v"(kv[0]))` / `v(dot)`) keep both halves loop-variant so LLVM cannot hoist them into 8 long-lived registers; only four Q registers are live per dot half. Values and FMA order are unchanged.
- **Fast compressed decode**: `e2pair[256]` is initialized in the prologue as `{e2m1_dec(lo nibble), e2m1_dec(hi nibble)}` per byte value; each compressed row now does 4 byte-extract `sdwa` + 4 `ds_read_b64` lookups + 1 `ds_read_b32` `e4sc` scale lookup + 8 multiplies (paired nibble order identical) instead of 16 extraction ops + 8 `ds_read_b32` + 7-op `csa_e4m3_scaled8` NaN/f16 decode per row. Window decode keeps the same `lut4[code] * win_sc[scale]` formula (values and operand order unchanged). `e4sc[b] = csa_e4m3_scaled8(b) * 256.0f` is computed with the same runtime expression as the baseline per-row scale, so even NaN byte bits match. The unified decoder is used for Split as well (its overlay LUT init and duplicate codec branch are removed; values are identical).
- **Two-row batching**: window and compressed loops step `(t, t+4)` pairs. Both rows’ global loads/scale-byte loads are issued up front (row B’s latency overlaps row A’s decode/dot/reduction/update), then each row executes the exact scalar `decode → dot → csa_ultra_sum64 → online-softmax update` sequence in `t` then `t+4` order. Odd tails run the single-row path. Since the updates still run sequentially in `t` order and every arithmetic operand/order is unchanged, the result is bit-exact (no kernel-level reassociation was introduced).
- All `if (idx<0 || idx>=cv)`/`short_idx`/`Split` range logic, zero-fill rules, inverse RoPE, BF16 rounding, WoA Q8 emit and ABI are unchanged.

**Gate results.** 40 VGPR / 58 SGPR / 8,244 B LDS / 0 scratch / 0 FLAT / `.text 10,296 B` — PASS. Occupancy remains 6 WGs/CU (grid-limited anyway). Audit: static `INS 1,219→2,084` (pair + odd-tail inlining duplicates the loop body; the per-window-pair loop body is 283 static instructions ≈141.5/row vs baseline 143/row, and the compressed decode drops ~23 instructions/row); `VLD 7→23`, `VMWAIT 7→15`, `LDavg 5.4→10.3` (both rows’ loads preloaded), barriers 3→4 (union retirement).

**CPU bit-exact parity** (`logs/cpu_parity_final.log`):
- `test_ds41_verify_batch_attn` (CPU replay of the real `vj_ds41_verify_csa_attn_m` and `vj_ds41_verify_csa_splitkv_m/reduce` kernels via the project’s multithreaded wave emulator, compared byte-for-byte with the independent scalar `vj_ds41_cpu_csa_attn_split` reference and serial ring/RoPE prefixes): **exit 0**, 124 log lines of `exact BF16, RoPE/ring, causal keys, undo` across M=2..12, `pos0 = 20, 124, 126, 128, 132, 256, 512, 1150`, `wph=1,2,3,4`, window-only and compressed regimes, plus TP3 capture and Split-KV template-replay checks.
- `test_ds41_verify_csa_ar_sol_cpu`: **exit 0** (AR V4 and M-shared CPU mirror checks).
- `test_ds41_verify_macro_fuse_cpu`: **exit 0** (host macro-fold packet replay M=8..12 exact, one-bit controls rejected).

**Offline projection.** The two-row batch removes one exposed global-load wait per pair (~half of the ~300–400-cycle load stalls), the compressed decoder cuts ~35% of that row type’s instruction count and halves its LDS lookups, and Q/LDS overlay reduces LDS. At `pos=93, M=4` (94 window + 47 compressed rows/WG) weighted projected speedup ~1.3× ⇒ **~43–45 µs/call, 1.7–1.8 ms/40L** (from 2.286 ms). At `pos=33, M=6` (34 window + 17 compressed, larger fixed prologue/epilogue share) projected ~1.15–1.25× ⇒ **~31–33 µs/call, 1.2–1.35 ms/40L** (from 1.533 ms). Note: the kernel is still bounded by the tiny `24×M` grid (only 96–144 WGs on 60 CUs); the structural next step would be host-enabled Split-KV (`wph=4` on the existing `vj_ds41_verify_csa_splitkv_m` + `vj_verify_macro_reduce` objects) for `pos < 128`, which is not done here to keep the patch kernel/ABI-only and bit-exact without changing launch geometry or workspace ownership.

---

## 5. Combined projected effect vs live `task-1800` baseline

| Kernel | Live BEFORE M=6 (`ms`) | Projected AFTER M=6 (`ms`) | Live BEFORE M=4 (`ms`) | Projected AFTER M=4 (`ms`) |
|---|---:|---:|---:|---:|
| `vj_woa_w4_verify_v3` (40×) | 2.030 (50.7 µs) | 0.52–0.76 (13–19 µs) | 1.509 (37.7 µs) | 0.52–0.76 |
| `vj_verify_macro_chain` (40×) | 1.684 (42.1 µs) | 0.60–0.84 (15–21 µs) | 1.684 (42.1 µs) | 0.60–0.84 |
| `vj_verify_macro_attn` (40×) | 1.533 (38.3 µs) | 1.20–1.35 (30–34 µs) | 2.286 (57.2 µs) | 1.70–1.80 (43–45 µs) |
| **Bucket total** | **5.247** | **~2.3–3.0** | **5.479** | **~2.8–3.4** |

That is a projected **`-2.2 to -2.9 ms/step`** at M=6 and **`-2.1 to -2.7 ms/step`** at M=4, meeting the `5.247 → ≤ 3.3–3.6 ms` target range. **All AFTER numbers are offline projections; the coordinator owns GPU hot-swap and live A/B certification.** Recommended swap order (independent objects): `vj_ds41_verify_macro_chain.hsaco` (biggest win, 32 VGPR single-round), `vj_ds41_verify_woa_v3.hsaco` (+`_m12` only if the M=12 object is rebuilt from source), `vj_ds41_verify_macro_attn.hsaco` (plus `csa_attn_m`/`splitkv_m` if those objects are also refreshed from the patched shared header). Run a bit-exact token/step A/B after each swap; if the coordinator measures woa occupancy (`4 WGs/CU`) to be a loss, revert only `vj_ds41_verify_woa_v3` by restoring the baseline object (`7ba2d5dc…`).

---

## 6. Exact reproduction commands (offline)

- Compile + gate a kernel: `cd work && nice -n 15 /srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I work -I work/ops/kernels -I repo -I repo/ops/kernels -I repo/include [-DVJ_VERIFY_M12 -mllvm -disable-machine-licm | -DVJ_DS41_CSA_PART=5|6] -o /dev/shm/x.bundle <src>`, unbundle with `clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906`, then `python3 repo/tools/vj_strict_gate.py --max-vgpr 40 --kernarg-map logs/kernarg_map.txt --src <modified-src> hsaco/<file>`.
- CPU parity binaries (all exit 0): see commands embedded at the top of `logs/cpu_parity_final.log` entries (`g++ -std=c++17/20 -O2 -ffp-contract=off -I work -I repo tests/test_ds41_verify_{macro_chain6,woa_v4,woa_v3_fast}_cpu.cpp`; batch-attn test linked against `repo/build-gpu/libvegajet_{core,models,universal,cli}.a` with `-fopenmp -pthread`).
- Patch check: `git -C repo apply --check verify_woa_chain_attn_crush.patch` → rc=0 (`logs/patch_check.log`).
- Source snapshot: `vj_ds41_verify_woa_v3.hip` sha256 `6e815c22…`, `vj_ds41_verify_macro_chain.hip` `ab120912…`, `vj_ds41_verify_macro_chain6.hpp` `07b13b40…`, `vj_ds41_verify_csa_attn_m.hiph` `181649e1…`, patch `a5100c13…`. Concurrently modified unrelated repo files (`ar_post_v5`, `dense_v5`, `hc_collapse_v2`, `router_onepass`, `core/*`) were not touched by this patch.
