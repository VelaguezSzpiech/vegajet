# DSpark Ultra V3 — `moe_gu_v3_batch` / `attention_v3_batch` / `woa_w4_v2` crush

**Scope and offline compliance.** This worker ran strictly offline on the CPU (`g++`, TheRock/clang 7.12 `hipcc` for `gfx906`, `llvm-objdump`, Python). It never opened `/dev/kfd`, never invoked `gpuq`, and never modified `/srv/dev-bulk/vj-ds41-swarm/repo` (the staged patch was only checked with read-only `git apply --check`; every build/test ran in private `/tmp/w81` copies). **No silicon measurement was taken here**: the only live numbers in this report are the supplied `task-1784` `DSPARK_MRI` numbers (`2.78 ms` total DSpark GPU; `moe_gu 0.434 ms / 144.6 µs-call`, `attention 0.253–0.332 ms / 84–110 µs-call`, `woa_w4_v2 0.256 ms / 85.3 µs-call`). Every AFTER latency is an explicit offline projection, not a GPU measurement.

Deliverables in this directory:
- `REPORT.md` (this file)
- `dspark_gu_attn_woa_crush.patch` — 2 files, 33,304 B, `git apply --check` **rc=0** against the live repo working tree
- `hsaco/vj_dspark_ultra_v3.hsaco` — 61,608 B, SHA-256 `8f495c80cea18a52cbcab2a46658e35fcdb031a4675ea6c89ef6ab516fe7f035`
- `hsaco/vj_dspark_ultra_v2.hsaco` — 31,336 B, SHA-256 `77c7072ac55305d0476f23855fdef8874dfc4a8a5d54377633802e8d35d34d2f` (**contains the live `vj_dspark_woa_w4_v2`**, see note below)
- `hsaco/vj_dspark_woa.hsaco` — 7,400 B, SHA-256 `bf4a6bb2ec24a2f182684ee65e576fb75fe908728854ec29d229f58d91e745ff` (recompiled from unchanged `ops/kernels/vj_dspark_woa.hip`; bit-identical to the live object)
- `hsaco/SHA256SUMS` — three-column `<sha256> <bytes> <name>`
- `logs/` — `gate_final_v3.log`, `gate_final_v2.log`, `audit_final_v3.log`, `audit_final_v2.log`, `audit_before_v3.log`, `audit_before_v2.log`, `cpu_parity_v3.log`, `cpu_parity_v2.log`, `patch_check.log`, `isa_metrics_before_after.json`

**Object naming note (verified in `core/vm_engine.cpp`).** The live kernel named `vj_dspark_woa_w4_v2` is **not** in `vj_dspark_woa.hsaco`; `ops/kernels/vj_dspark_woa.hip` holds the v1 `vj_dspark_woa_w4`. `vm_engine.cpp` dispatches `vj_dspark_woa_w4_v2` with `dsp->object = vjdsparkv2::kObject` (`"vj_dspark_ultra_v2.hsaco"`, compiled from `ops/kernels/vj_dspark_ultra_v2.hip`, whose symbol table lists `vj_dspark_woa_w4_v2`, `vj_dspark_woa_prep_v2`, …). The measured 85.3 µs kernel was therefore optimized in `ops/kernels/vj_dspark_ultra_v2.hip`, and both `vj_dspark_ultra_v2.hsaco` (changed) and `vj_dspark_woa.hsaco` (unchanged, re-staged for the literal deliverable list) are provided.

**Exact compile / baseline reproduction.** Both live objects were reproduced byte-for-byte offline with the CMake-exact command `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I <repo>` (+ `clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --unbundle`), confirming the compiler invocation and giving exact BEFORE ISA:
- `vj_dspark_ultra_v3.hsaco` BEFORE `db6fb64594b9e03d299bd79ff8c9b8cbc0117e5f75f7abd2af3382bc25d4db28` (59,816 B) — matches live `build-gpu/hsaco/`
- `vj_dspark_ultra_v2.hsaco` BEFORE `4784bce9b9d15747d5605d8e413b3d1431fd3dae28aa8e4c05034f37791f89fe` (27,240 B) — matches live `build-gpu/hsaco/`
- `vj_dspark_woa.hsaco` BEFORE `bf4a6bb2ec24a2f182684ee65e576fb75fe908728854ec29d229f58d91e745ff` (7,400 B) — matches live `build-gpu/hsaco/`

Geometry used for every count (Recipe D, TP=3): `d_model=5120`, local expert `inter=768` (`nb=24` inter blocks, `steps=5` of 32 lanes over `nbd=160` K blocks), 128 experts, top-3, 5 queries (`M=5` fixture), `woa_w4_v2`: `groups=8`, `R=1024`, `dg=4096` (`nb=128` blocks, 2 blocks/lane), attention: 64 heads × 5 queries (`pairs=320`), `count = min(pos+1, 128)` window rows + `block_rows` block rows, KV row = 528 B (512 FP8 sign-magnitude codes + 16 E8M0 exponent bytes).

---

## 1. Root-cause diagnosis (BEFORE, from ISA)

### 1.1 `vj_dspark_moe_gu_v3_batch` — 144.6 µs/call, 48 VGPR / 8,960 B LDS / 5 WGs/CU
Weight traffic is `15 × 3.44 MB = 51.6 MB` routed Q3 + `3 × 4.42 MB = 13.3 MB` shared W4 (the shared WG walks its 184 KB weight slice in 3 query passes of ≤2 queries) = **64.9 MB** (HBM2 floor = 90.8 µs at 715 GB/s; 78.4 µs if shared were streamed once).
- **Per-row re-compaction of the activation.** The routed loop called `q3_block_dot`, which re-runs four `compact()` bit permutations of the *activation* inside every `(row, block, query)` iteration (~60 dependent ALU instructions). The disassembly showed the long `v_and/v_lshr/v_perm_b32`, `v_lshl_or` sequence in full inside the inner loop for every row, although all 4 rows / all 8 warps of a WG read one shared activation tile.
- **Separate gate/up passes, 64-bit address chains, generic shuffles.** `u = 0/1` ran two separate weight-stream loops (one weight stream in flight ⇒ exposed HBM latency); scale loads used `at<const uint*>` 64-bit pointer arithmetic; the 32-lane reduction used `sum_w<32>` (`__shfl_xor(...,32)`), which lowered to `ds_bpermute` + lane-compare/cndmask/index setup per level (21 `ds_bpermute` static, 5 index VGPRs live).
- **Occupancy 5 WGs/CU** (`__launch_bounds__(256,5)`, 48 VGPR) and a shared/routed branch inside the hot loop that kept both bodies' state live.

### 1.2 `vj_dspark_attention_v3_batch` — 84–110 µs/call, 62 VGPR / 0 LDS / 4 WGs/CU
The baseline is a latency-bound serial KV loop (one 64-lane wave per `(query, head)`, 320 active waves, 133 KV rows each):
- **Decoded 4× redundantly.** Every wave loaded 16 byte-sized globals per lane per row (8 codes + 8 exponents) and ran 8 `decode_row`s. The exponent loads (`p[512 + i/32]`) were lowered to **8 independent 64-bit address pairs** (16 VGPRs) with per-load `v_add_co/v_addc` chains, and globals were consumed with descending `vmcnt(15)…(0)` waits on the row's critical path (no row prefetch).
- **Six generic `__shfl_xor(...,64)` reductions** lowered to `v_xor + v_cmp + v_cndmask + v_lshl + ds_bpermute + s_waitcnt + v_add` per level with 5 extra index VGPRs.
- **Two full `sincosf` polynomials per wave** (prologue q rope + epilogue o rope, identical angle), plus 8 `__shfl_xor(r3/y3, 1, 64)` generic lowerings.

### 1.3 `vj_dspark_woa_w4_v2` — 85.3 µs/call, 36 VGPR / 0 LDS / 7 WGs/CU
Weight image = 18.87 MB (`groups*R*(dg/2 + dg/16)` = 16.78 + 2.10 MB, floor 26.8 µs at 715 GB/s). Per lane per block iteration the baseline loaded weight (`b128` + `b16`, 1 VFMA chain per query) and then, for each of 5 queries, **rebuilt three 64-bit addresses** (`v_mov + v_add_co + v_addc` × 3) for `lo`, `hi` and `Meta`, with `s_waitcnt vmcnt(2)/(1)/(0)` after every query and a `w4_sched_fence()` (sched_barrier + asm memory clobber) between tokens. The Q=5 block loop measured **~134 instructions per block iteration** (5 queries), all loads serialized behind the fences; `w4_sub`/epilogue reduction used generic `__shfl_xor(acc,32,64)` lowering and executed 5 tokens sequentially (30 LDS round-trips per wave).

---

## 2. What the patch changes

### 2.1 `ops/kernels/vj_dspark_ultra_v3.hip` — `vj_dspark_moe_gu_v3_batch` (now 40 VGPR, 6 WGs/CU)
- **Split paths.** `gu_compute<bool Shared>` is instantiated once for the routed Q3 path and once for the shared W4 path, so no shared/routed branch remains in the hot loop and the two paths' state never overlaps.
- **Pre-compacted activation (routed).** Staging (`tid < nbd`, once per active query per WG) writes `Cmp4{q3_compact(U4)}` into the `s_c[2][160]` LDS tile (`q3_compact` = the 4 `compact()` dot8 operands, a pure bit permutation of the 16-byte codes) + `F2H` `{scale, sum}` into `s_s[2][160]` (same 8,960 B total as before, incl. `v[2][5][32]`).
- **Gate & up merged.** One block walk streams gate and up weights together (two independent weight streams + one activation read) with four accumulators; Q3 weights are unpacked **once per weight block** (`Q3W q3_unpack`, reused by every query in the group) and dotted with `q3_dot_u` (4 `v_dot8_i32_i4` only — the ~60-instruction activation compaction is gone from the inner loop). Shared W4 uses the packed nibble tile + `dot8x4_act`.
- **Raw buffer loads.** Routed weights/scales use the same audited helpers as DeepSeek #9's `moe_down_v3` (`raw_b96` + `raw_b32` at 32-bit byte offsets); new `raw_b16` (same descriptor construction, cache policy 3) serves the shared W4 scale plane. No 64-bit address chains in the inner loop.
- **Exact arithmetic preserved.** Identical per-lane rotated chunk order (`chunk = (r&15)%steps`, shared chunk 0), identical FMA chain (`fmaf(d0, sx.x*p - d1*sx.y, acc)` and `fmaf(float(dot8x4), wsc*scale, acc)`), identical shared/routed query grouping and `quant_v3<true>` epilogue. Reduction `sum_w<32>` replaced by the identical 32-lane XOR tree lowered via `ds_swizzle` (`sum32`), removing the `ds_bpermute`/cndmask sequence and 5 index VGPRs.
- `__launch_bounds__(256, 6)` (V3_ENTRY) gives **40 VGPR / 0 spill / 0 scratch**; LDS stays 8,960 B ⇒ **6 WGs/CU** (was 5).

### 2.2 `ops/kernels/vj_dspark_ultra_v3.hip` — `vj_dspark_attention_v3_batch` (now 40 VGPR, 6 WGs/CU)
- **WG-shared, double-buffered LDS row decode.** The four 64-lane waves of a WG are distinct `(query, head)` pairs that read the same KV rows, so each 512-element row is decoded **once per WG** into `s_kv[2][8][64]` (2 × 2 KiB): thread `tid` decodes value `tid` and `tid+256`; each wave reads `s_kv[cur][0..7][lane]` with paired `ds_read2st64_b32`. Alternating buffers need **one `__syncthreads()` per row**.
- **Row-ahead prefetch.** The next row's raw code/exponent bytes (4 coalesced `global_load_ubyte` per lane, issued at the top of the iteration and consumed after the current row's compute) are loaded before the current row's LDS read/dot/reduction/softmax; row pointers advance incrementally (`window + 528` then `block`) with no per-row multiply/select.
- **FP8 byte→fp32 LUT in LDS.** `s_lut[256]` (1 KiB, built once per WG from `half(sign-magnitude byte)`) removes the per-value sign-magnitude shift/mask/`v_cvt_f32_f16` construction; decode becomes `s_lut[c] * (scale(e) * 256.f)` with the identical `scale = e ? as_f32(e<<23) : 0x1p-127f; scale*256` expression, preserving exact IEEE bits.
- **Exact reduction via swizzles.** The 64-lane XOR tree stays `s=32,16,8,4,2,1` but `s=32` is a single pre-`xor` `ds_bpermute` (`wave_xor32`) and `s=16..1` are `ds_swizzle` SWAP16..1 (`w4_xor_f`); no cndmask/index VGPR sequences.
- **Rope.** Same angle expression, same `sincosf_local`/paired-lane rotation in prologue and epilogue, but `__shfl_xor(...,1,64)` replaced by `ds_swizzle` SWAP1 (`w4_xor_f<1>`). (Parking the sincos pair in LDS across the KV loop was tested but pushed the allocator to 41 VGPR; the final version recomputes the epilogue sincos and stays at 40 VGPR with 0 spills.)
- LDS total **5,120 B** (≤ 9,600), VGPR **40**, spill 0, `__launch_bounds__(256,6)`.

### 2.3 `ops/kernels/vj_dspark_ultra_v2.hip` — `vj_dspark_woa_w4_v2` (now 37 VGPR, 0 spill, 0 FLAT)
- **Compile-time query count.** `woa_v2_body<Q>` instantiated for `Q=1..5` from `a.queries`, removing the per-token `if (t < a.queries)` branches and their predicate skips.
- **Raw buffer resources for every activation plane.** One `vj_w4_make_src` descriptor per query (`xs0..xs4`, weights/codes/scales as before) plus a new `w2_load_b64` (`raw_buffer_load_b64`, policy 0) for `Meta`; the three byte offsets (`16*i`, `16*(stride+i)`, `32*stride+8*i`) are computed once per block iteration and reused for all queries — no per-load 64-bit address math and **no `w4_sched_fence()`**.
- **Two-token load groups.** Tokens are issued as `(lo,hi,mu)` pairs before their dot blocks (`Q=5 ⇒ (0,1),(2,3),(4)`), so 4–6 weight/activation loads are in flight per block iteration. The dot/FMA expression order per token is unchanged (`w4_dot_word` chain then `fmaf(float(d-m.sum), sc*m.scale, acc[t])`).
- **No early return.** Out-of-range tail rows (`r >= a.rows`) clamp `roff` to row 0 and skip stores (`row_ok`), which removes the function-wide exec mask and lets the kernel end with an unconditional `s_waitcnt vmcnt(0) lgkmcnt(0); s_endpgm` (audit `DRAIN OK`; the earlier early-return form flagged terminal drain).
- **Epilogue.** `xor32` via a single precomputed `ds_bpermute` index `(lane^32)<<2` (`w2_xor32`) then the `w4_xor_f<16..1>` swizzle tree per token; `MUL32` static count 1 → **0**.
- Result: **37 VGPR, 56 SGPR, 0 LDS, 0 scratch, 0 FLAT, 0 MUL32**; Q=5 block loop measured **87 instructions per block iteration** (was ~134) with VMWAIT 7→17 *for twice the static bodies* / per-body VM waits and LDavg 10.8→18.0.

**Untouched kernels.** `f32_v3`, `moe_down_v3`, `tile_w4a4_v3`, `qb_store_v3`, `ob_hcpost_v3`, `markov_step_v3`, `woa_prep_v2`, `tile_w4a4_v2`, `markov_v2`, `argpart_v2`, `argmax_v2` have **bit-identical normalized disassembly** to the live BEFORE objects (only symbol-relative branch target hex formatting differs; `logs/patch_check.log`). DeepSeek #9's `moe_down_v3`/`qb_store_v3`/`ob_hcpost_v3`/`tile_w4a4_v3`/`markov_step_v3` are 100 % intact.

---

## 3. Exact ISA / VGPR / LDS / occupancy BEFORE vs AFTER

Compiled with the CMake-exact command; BEFORE = live `db6fb645…` / `4784bce9…`; AFTER = staged `8f495c80…` / `77c7072a…`. `waves/SIMD = floor(256 / ceil4(VGPR))`; `WGs/CU = min(waves/SIMD, floor(65536/LDS), 10)`.

| Kernel | VGPR B→A | SGPR B→A | LDS B→A | SCR | TEXT B→A | FLAT | MUL32 B→A | waves/SIMD B→A | **WGs/CU B→A** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vj_dspark_moe_gu_v3_batch` | 48 → **40** | 76 → 68 | 8,960 → 8,960 | 0 | 4,548 → 6,808 | 0 | 4 → 5 | 5 → **6** | **5 → 6** |
| `vj_dspark_attention_v3_batch` | 62 → **40** | 33 → 25 | 0 → 5,120 | 0 | 4,616 → **4,144** | 0 | 5 → 5 | 4 → **6** | **4 → 6** |
| `vj_dspark_woa_w4_v2` | 36 → **37** | 53 → 56 | 0 → 0 | 0 | 2,552 → 6,460 | 0 | 1 → **0** | 7 → 6 | 7 → 6 |
| `vj_dspark_f32_v3_batch` (untouched) | 21 → 21 | 48 → 48 | 8,320 → 8,320 | 0 | 7,512 | 0 | 2 | 10 → 10 | 6 → 6 |
| `vj_dspark_moe_down_v3_batch` (untouched) | 31 → 31 | 62 → 62 | 3,616 → 3,616 | 0 | 3,444 | 0 | 7 | 8 → 8 | 8 → 8 |
| `vj_dspark_tile_w4a4_v3` (untouched) | 36 → 36 | 96 → 96 | 6,560 → 6,560 | 0 | 3,936 | 0 | 2 | 7 → 7 | 7 → 7 |
| `vj_dspark_qb_store_v3` (untouched) | 35 → 35 | 73 → 73 | 6,560 → 6,560 | 0 | 8,580 | 0 | 2 | 7 → 7 | 7 → 7 |
| `vj_dspark_ob_hcpost_v3` (untouched) | 35 → 35 | 72 → 72 | 6,560 → 6,560 | 0 | 4,644 | 0 | 2 | 7 → 7 | 7 → 7 |
| `vj_dspark_markov_step_v3` (untouched) | 26 → 26 | 62 → 62 | 4,132 → 4,132 | 0 | 7,228 | 0 | 1 | 9 → 9 | 9 → 9 |
| `vj_dspark_woa_prep_v2` (untouched) | 11 → 11 | 20 → 20 | 320 → 320 | 0 | 984 | 0 | 0 | 10 → 10 | 10 → 10 |
| `vj_dspark_tile_w4a4_v2` (untouched) | 36 → 36 | 86 → 86 | 9,600 → 9,600 | 0 | 4,600 | 0 | 0 | 7 → 7 | 6 → 6 |
| `vj_dspark_markov_v2` / `argpart_v2` / `argmax_v2` (untouched) | 20/12/11 | 25/34/44 | 0/32/0 | 0 | 1,384/3,236/3,224 | 0 | 1/0/0 | — | — |

Static ISA-audit metrics (diagnostic, `logs/audit_*`):

| Kernel | INS B→A | VLD B→A | X4 B→A | VMWAIT B→A | x4/wait B→A | LDmin/LDavg B→A | DRAIN | HAZ | STATUS |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| `moe_gu_v3_batch` | 913 → 1,329 | 16 → 25 | 3 → 6 | 15 → 21 | 0.20 → 0.29 | 2/5.7 → 2/13.1 | FAIL(1)* → FAIL(1)* | 0 | FLAG* |
| `attention_v3_batch` | 874 → **788** | 29 → **21** | 0 → 0 | 4 → 6 | 0.00 → 0.00 | 11/39.6 → 5/20.1 | OK → OK | 0 | **PASS** |
| `woa_w4_v2` | 472 → 1,232 | 17 → 55 | 11 → 35 | 7 → 17 | 1.57 → 2.06 | 8/10.8 → 2/18.0 | OK → OK | 0 | FLAG(low_x4) |

\* `TERMINAL_DRAIN` on `moe_gu_v3_batch` is the unchanged baseline early-return-tail flag (same as `f32_v3`/`moe_down_v3`, inherited from `if (!mask) return;` paths); it is diagnostic-only and `audit` returns rc=0 (as in the w80 baseline log). Static INS growth on `gu`/`woa` reflects compile-time-specialized second paths (shared/routed, `Q=1..5`) while the dynamic hot loops shrink (see §4).

---

## 4. Verification (all fresh, offline)

- **Bit-exact CPU parity — PASS (both tests, CMake-exact flags `-O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic -fopenmp -ffp-contract=off`)**:
  - `tests/test_ds41_dspark_ultra_v3_cpu.cpp` → `ok f32_v3 workgroup+bf16 bit-exact`, `ok moe_gu_v3 + moe_down_v3 bit-exact`, `ok tile_w4a4_v3 bit-exact`, `ok attention_v3 + q/o rope bit-exact`, `ok compact local head bit-exact; wrong sink detected`, `ok ob_hcpost_v3 bit-exact`, `ok markov_step_v3 embed+bias+argmax bit-exact`, `ok qb_store_v3 dense + KV bytes bit-exact` (`logs/cpu_parity_v3.log`, rc=0).
  - `tests/test_ds41_dspark_ultra_v2_cpu.cpp` → `stage 0/1/2: exact token 159/3/1095`, which includes the `memcmp` of `vj_dspark_woa_w4` vs `vj_dspark_woa_w4_v2` (multi-query, `dg=3104` K-tail, partial 4-row WG) and the tile/markov V2 parity (`logs/cpu_parity_v2.log`, rc=0).
- **Strict ISA gate — PASS (rc=0, exact CMake args incl. `--kernarg-map`, manifest `vj_hsaco_gate`, and `--src` banned-asm scan)**: `logs/gate_final_v3.log` (`--max-vgpr 64 --max-lds 9600`) and `logs/gate_final_v2.log` (`--max-vgpr 40 --max-lds 9600`). 0 spills, 0 scratch/private segment, 0 FLAT, 0 `s_bfe_i64`, 0 denied ISA, `lds_dword=0`; all kernels ≤ 40 VGPR except untouched ones already ≤ 36. Diagnostic `--audit` rc=0 on both.
- **Patch check (`logs/patch_check.log`)**: `git apply --check` **rc=0** against the live `/srv/dev-bulk/vj-ds41-swarm/repo`. Applying the patch to a fresh copy of the live `ops/ + core/ + include/ + tests/` and rebuilding with the CMake-exact command reproduces the staged `vj_dspark_ultra_v3.hsaco` (`8f495c80…`) and `vj_dspark_ultra_v2.hsaco` (`77c7072a…`) byte-for-byte; all 11 untouched kernels match the live objects' normalized disassembly exactly.
- Caveat: `vj_dspark_ultra_v3.hsaco` build in `/tmp/w81` used the current live kernel dependency headers (13 header files hash-verified identical to the live repo). If another worker edits shared DSpark headers, re-check.

---

## 5. Offline dynamic-work model and projected latency (NOT silicon)

Method: wave-instruction issue model `60 CU × 1.725 GHz × 1 wave64-instr/CU-cycle = 1.035e11 wave-instr/s` (validated on the BEFORE objects: baseline attention ≈ 6.5M wave-instr ⇒ 63 µs floor vs measured 84–110 µs ⇒ 1.3–1.75× stall; baseline `woa_w4_v2` ≈ 3.65M ⇒ 35 µs floor vs measured 85.3 µs ⇒ 2.4× stall from serialized 64-bit address chains + `vmcnt(0)` waits); HBM2 floors at the measured 715 GB/s.

| Kernel (3 calls) | Live BEFORE µs/call | Changes (dynamic) | Projected AFTER µs/call | Saving (3 calls) |
|---|---:|---|---:|---:|
| `vj_dspark_moe_gu_v3_batch` | 144.6 | Routed Q3 step body ≈ 95 → ~55 instr for **both** matrices (activation compaction moved out of the loop, weight unpack shared across queries, raw 32-bit offsets); gate/up merged (2 weight streams in flight); shared W4 body merged & raw loads; 32-lane xor via `ds_swizzle`; 5→6 WGs/CU. Dynamic inner-loop wave-instr ≈ 6.1M → ~2.6M (−57 %). **HBM floor 90.8 µs** (64.9 MB with shared 3× re-read). | **95–120** | **0.075–0.15 ms** |
| `vj_dspark_attention_v3_batch` | 84–110 | Per-row 16 global byte loads replaced by WG-shared double-buffered decode (192 WGs instead of 320 waves, 512 decodes/row instead of 853), row-ahead prefetch hides L2 latency, LUT removes half construction (audit INS 874→788, VLD 29→21, LDavg 39.6→20.1), swizzle reduction, no exponent-address/indices VGPRs (62→40, 6 WGs/CU). Dynamic ≈ 6.5M → ~6.1M wave-instr (issue floor ≈ 59 µs, latency now hidden: all 768 waves participate in the loop, 3.2 waves/SIMD balanced). | **55–75** | **0.03–0.13 ms** |
| `vj_dspark_woa_w4_v2` | 85.3 | Per-block Q=5 loop 134 → **87 instructions** (raw buffer offsets for `lo/hi/Meta`, no fence, 2-token load groups), epilogue `ds_bpermute`+`ds_swizzle`, 0 MUL32, 0 spill; dynamic ≈ 3.65M → ~2.6M wave-instr (issue floor ~25 µs; HBM weight floor 26.8 µs; remaining gap = L2 activation latency: 52 MB of L1/L2 activation reads). | **50–65** | **0.06–0.105 ms** |
| **These 3 kernels** | **0.943–1.022 ms** | — | **~0.60–0.78 ms** | **~0.17–0.39 ms** |

- **Projected DSpark GPU total:** `2.78 ms → ~2.39–2.61 ms` (−0.17 to −0.39 ms). The conservative side assumes ~80–90 % of the issue/HBM floors; the upper side assumes the serial latency chains shrink with the new prefetch/swizzle structure (as seen in the audit LDavg/INS changes).
- **Honest note on the `1.8–2.0 ms` target:** this is **not** reached by these three kernels alone. They sum to 0.94–1.02 ms today; even at our projected 0.60–0.78 ms, the remaining `2.78 − 0.95 = 1.83 ms` of other kernels (`hc_pre_fused 0.195`, `qkv_dense 0.118`, `hc_post_ar 0.096`, `tile_w4a8 0.079`, `router 0.053`, `qkv_norm 0.047`, …) plus the ~5–6 µs/packet stamp/dispatch overhead across 55 packets exceeds 1.8 ms, so ≤ 2.0 ms also requires the parallel workers' wins and/or dispatch-fence reduction. The main remaining intra-kernel floors here:
  - `moe_gu_v3_batch`: HBM floor is **90.8 µs/call** while the shared W4 expert is streamed once per ≤2-query pass (3× = 13.3 MB). That 3-query/5-query single-pass shared design is the next big `moe_gu` lever (would lower the floor to 78.4 µs and cut ~33 % of shared-path work); it needs a 3-query LDS tile with scale reads from global (the 8,960 B LDS and 40-VGPR budget had no room for a 3-query 24 B/block tile).
  - `attention_v3_batch`: issue-bound at ~59 µs because the WG's 4 lane-quarters decode one row together and inactive `(query,head)` waves of a WG (448 of 768 waves) still execute loop+decode+barrier. Packing pairs so all 4 waves of a WG are active would remove ~0.9M idle-wave loop instructions but unbalances 80 WGs over 60 CUs; a 2-wave (128-thread) WG or cross-WG row decode would be the next structural step.
  - `woa_w4_v2`: ~2.4× above the 26.8 µs weight floor because the 5 queries re-read 40 B/block of activation from L2 (`52 MB` of L1/L2 traffic). Staging activation in LDS would need 3-query chunks (`3×64×40 = 7.7 KiB`) plus a 3rd shared-tile dimension; with 37 VGPR and 0 LDS the current version chose MLP + low registers over LDS staging.

---

## 6. Patch map

`dspark_gu_attn_woa_crush.patch` (2 files, 640 diff lines, 33,304 B, `git apply --check` rc=0):
1. `ops/kernels/vj_dspark_ultra_v3.hip`
   - new helpers: `raw_b16`, `Q3W`/`q3_unpack`/`q3_dot_u`, `dot8x4_act`, `decode_scale`, `wave_xor32`, `v3_lane0` (readfirstlane);
   - rewritten `vj_dspark_moe_gu_v3_batch` as `gu_compute<Shared>` (pre-compacted `Cmp4` activation tile, merged gate/up raw-buffer walk, shared W4 path, `sum32` ds_swizzle, `__launch_bounds__(256,6)` ⇒ 40 VGPR / 6 WGs/CU); `batch_dot_v3`, `invalid_ids_v3`, `routes` untouched;
   - rewritten `vj_dspark_attention_v3_batch` (WG-shared double-buffered LDS row decode, row-ahead prefetch, 256-entry FP8 byte→fp32 LDS LUT, `ds_swizzle`/single-`ds_bpermute` 64-lane XOR tree, `ds_swizzle` rope pair swap, `__launch_bounds__(256,6)` ⇒ 40 VGPR / 0 spill);
   - all other kernels (`f32_v3`, `moe_down_v3`, `tile_w4a4_v3`, `qb_store_v3`, `ob_hcpost_v3`, `markov_step_v3`) and `kernargs`/ABI untouched (normalized disassembly identical).
2. `ops/kernels/vj_dspark_ultra_v2.hip`
   - new helpers: `V2_DEV woa_lane0` (readfirstlane), `w2_load_b64` (raw buffer b64), `w2_xor32` (pre-indexed `ds_bpermute`);
   - rewritten `vj_dspark_woa_w4_v2` as `woa_v2_body<Q>` for `Q=1..5` (raw buffer resources for all activation planes, 32-bit byte offsets computed once per block, 2-token load groups, no `w4_sched_fence()`, row clamp instead of early return so the kernel ends with an unconditional wait, sequential per-token epilogue with `w2_xor32` + `w4_xor_f`, `w4_drain_all`) ⇒ 37 VGPR / 0 spill / 0 FLAT / 0 MUL32 / `DRAIN OK`;
   - all other V2 kernels (`woa_prep_v2`, `tile_w4a4_v2`, `markov_v2`, `argpart_v2`, `argmax_v2`) untouched (normalized disassembly identical).
