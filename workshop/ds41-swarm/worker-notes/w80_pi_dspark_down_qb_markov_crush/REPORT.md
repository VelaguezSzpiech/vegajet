# DSpark Ultra V3 — Top-4 Kernel Crush (`moe_down_v3_batch`, `qb_store_v3`, `ob_hcpost_v3`, `markov_step_v3`)

**Scope and offline compliance.** This worker ran strictly offline on the CPU (`g++`, TheRock/clang 7.12 `hipcc` for `gfx906`, `llvm-objdump`, Python). It never opened `/dev/kfd`, never invoked `gpuq`, and never modified `/srv/dev-bulk/vj-ds41-swarm/repo` (the staged patch was only checked with `git apply --check`; every build/test ran in private `/tmp/w80` copies). The **only** silicon numbers here are the supplied live measurements from `task-1543` (`2.688 ms` total, per-kernel µs/call); every AFTER number is an explicit offline projection, not a GPU measurement.

Deliverables in this directory:
- `REPORT.md` (this file)
- `dspark_down_qb_markov.patch` — 2 files, 44,125 B, `git apply --check` **rc=0** against the live repo working tree
- `hsaco/vj_dspark_ultra_v3.hsaco` — 59,816 B, SHA-256 `db6fb64594b9e03d299bd79ff8c9b8cbc0117e5f75f7abd2af3382bc25d4db28`
- `hsaco/SHA256SUMS` — three-column `<sha256> <bytes> <name>`:
  `db6fb64594b9e03d299bd79ff8c9b8cbc0117e5f75f7abd2af3382bc25d4db28 59816 vj_dspark_ultra_v3.hsaco`
- `logs/` — `gate_final.log`, `audit_final.log`, `cpu_parity_final.log`, `isa_metrics_before_after.json`, `patch_check.log`

---

## 1. BEFORE baseline identification (exact, reproduced offline)

The live `build-gpu/hsaco/vj_dspark_ultra_v3.hsaco` is SHA-256 `9b2986e1ce2740cdcf2a471e74577560add672c779c87e9216d651cca26f530a` (61,400 B, the w76 `dspark_sub1p5ms.patch` object). Reproducing that hash offline confirmed the compiler invocation (`hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, unbundle `hipv4-amdgcn-amd-amdhsa--gfx906`) and gave an exact BEFORE object for ISA/occupancy comparison.

Note on repo state at staging time: the repo working tree already contains every w76 patch file **except** `ops/kernels/vj_dspark_ultra_v3.hip`, which is still the pre-w76 943-line source (`sha256 6b51ad19…`, file mtime 20:28). `dspark_down_qb_markov.patch` therefore carries the diff from that current repo source to the final **post-w76 + optimized** source (`sha256 49f9c8ec…`, `ops/kernels/vj_dspark_ultra_v3.hip`), so after applying the patch the tree source is exactly consistent with the staged hsaco. `core/vm_engine.cpp` is patched against the repo's current working-tree copy (mtime 21:26).

---

## 2. Root-cause diagnosis (ISA + geometry evidence)

Live geometry used for every count below: Recipe D TP=3, `d_model=5120`, local expert `inter=768` (`nbi=24` blocks of 32, `steps=1`), 128 experts, top-3 over `n=5` rows (≤15 route slots), `dense` tiles `rows=5120, cols=8192` (`nb=256` blocks), `m=5`; Markov head `rows=10944, cols=256`, `Q8Exact` (`3,151,872 B/step`). Each `vj-dspark-mri` delta includes a small fixed stamp/dispatch overhead (~5–6 µs, measured by trivial packets: `lookup=6.4 µs`, `hc_pre=6.9 µs`).

### 2.1 `vj_dspark_moe_down_v3_batch` — 162.6 µs/call, 28.0 MB/stage (HBM2 floor 39.2 µs @715 GB/s)
BEFORE: `VGPR 39 / SGPR 68 / LDS 9,120 B / TEXT 3,896 B / 830 static ins`, 6 WGs/CU (both VGPR `39→40` granule and LDS bound).
- **Instruction-bound, not bandwidth-bound (172 GB/s = 24% of 715 GB/s).** Per 32-lane row-warp the owner loop runs 15 times; at each owner every warp recomputes `route_mask` from global `ids` (`~200` dependent scalar/vector instructions with `vmcnt(0)` waits per owner in the ISA), then loops `q < batch.n` with a **runtime-indexed `acc[5]` register array lowered to `v_cndmask` select chains** around every FMA, then reduces with `sum_w<32>` which lowers to **5 `ds_bpermute_b32` + lane-compare/select sequences (~35 instructions)** instead of swizzles. `chunk = (rr & 15) % steps` emits a float-reciprocal integer-modulo sequence. Reconstructed dynamic count ≈ 6.5K wave-instructions/wave × 2,560 waves (`640 WG × 4 waves`) ≈ 16.6M wave-instr ≈ 161 µs at the full gfx906 issue rate (60 CU × 1 wave64/cycle × 1.725 GHz = 1.035e11 wave-instr/s) — exact match with the measured 162.6 µs.
- Scale read as 32-bit word `ws[(r*nb+b)/2]`, Q3 weight as `raw_b96`; each 32-value block runs `q3_block_dot` which recomputes four `compact()` bit-permutations of the **activation** (shared across all 8 row warps) inside every row.

### 2.2 `vj_dspark_qb_store_v3` (85.6 µs) and `vj_dspark_ob_hcpost_v3` (75.4 µs) — 23.6 MB weights (floor 33 µs)
BEFORE (shared `TileV3` body): `LDS 9,600 B` with `VGPR 35/36` → VGPR allows 7 waves/SIMD (7 WGs/CU) but **LDS 9,600 B caps occupancy at 6 WGs/CU** (`64 KiB / 9,600 B = 6.8`). `TEXT 4,884 B (ob) / 9,192 B (qb)`, `965 / 1,644` static ins.
- 96-block chunk loop (3 iterations for `nb=256`, 2 barriers/chunk). Staging uses only `tid < 96` (2 of 4 waves, half-masked in wave 1) and serializes 5 tokens × (`buffer_load_dwordx4` + **8-byte** `meta_at` `raw_b64` scale) with `w4_sched_fence()` (`sched_barrier + asm memory clobber`) between token groups; 160 of 256 threads idle during the critical staging latency.
- Compute emits `ds_read_b128` + `ds_read_b32` per `(h,t)` with a full `lgkmcnt(0)` wait before each dot group (scale LDS reads not paired); 3 h blocks unrolled.
- **ob epilogue is the hidden second hog:** `#pragma unroll 1` single-lane (`!lane`) loop per token does 4 residual + 16 `comb` + 4 `post` `global_load_dword` + 4 stores + ~36 FP ops per token — ~590 wave-instructions/wave (≈ 40% of the whole kernel) with only 1 active lane per 32-lane half. Confirmed from the 24-load/4-store per-token ISA sequence.
- qb additionally carries the 5-WG `block_store_row` tail after the 640 dense WGs, which runs alone with full memory latency exposed (qb ≈ ob + ~10 µs).

### 2.3 `vj_dspark_markov_step_v3` — 59.8 µs/call (3.15 MB weights, floor 4.4 µs)
BEFORE: `VGPR 18 / LDS 4,132 B / TEXT 7,020 B`, grid `((10944+3)/4) = 2,736 WGs` (10,944 waves, one row per 64-lane group).
- Every WG executes `v3_atomic_add` = `global_atomic_add … glc` **+ `buffer_wbinvl1_vol`** (`__ATOMIC_ACQ_REL, agent`) on the **same** arrival counter: 2,736 serialized same-address L2 atomics + 2,736 L1 volatile invalidates. At ~20–30 cycles serialization this alone is ~30–50 µs, the dominant term.
- The last WG folds `2,736` partial records in a `p += 256` loop (11 dependent iterations of two 4-byte global loads each), then does the TP mailbox exchange (2× `__threadfence_system` + peer flag poll + `s_sleep` spin + `raw_b64` pair fold). Only the 2,736-wave grid ramp/teardown + atomics + fold separate it from the collective floor.
- Per-row arithmetic is already tiny (~2 iterations × ~15 instructions); `semb` embedding LDS staging is fine but was replicated by all 2,736 WGs.

---

## 3. What the patch changes

### 3.1 `ops/kernels/vj_dspark_ultra_v3.hip`
New helpers: `raw_b32` (32-bit raw-buffer load, same SRD/flag-0 as `raw_b64`/`raw_b128`), `scale_at_v3` (reads only the 4-byte `MetaV3::scale` at offset `8*i`), `q3_compact` (all four `compact()` dot8 operands of one A4 block) and `q3_dot_c` (weight unpack + 4 `dot8` from pre-compacted activation words).

1. **`vj_dspark_moe_down_v3_batch` rewritten (`V3_ENTRY8`, `__launch_bounds__(256, 8)`):**
   - Walks route slots in exact V2 `(q, j)` order (`q=0..n-1`, `j=0..top_k-1`) with the exact V2 per-lane block order, FMA chain and 32-lane XOR tree (`sum32` → `ds_swizzle` 5 ops instead of 35 `ds_bpermute` ops). Invalid ids (`>= experts`) keep `part=0.f` and still fold `z = fmaf(weights[j], part, z)`.
   - Each slot's A4 activation is **pre-compacted once** (`q3_compact`: the 4 `compact()` words are a pure bit permutation of the 16-byte codes) by `tid < nbi` into a **double-buffered LDS tile** (`2×72 × (16+8) B = 3,456 B`); all 8 row warps read the compacted `uint4` + `F2H` scales. Alternating buffers allow **one `__syncthreads()` per slot** (the next slot writes the other buffer; the barrier orders compute of slot `s` before staging of `s+2`).
   - `steps == 1` fast path (live `nbi=24`) removes the runtime modulo and the `i < steps` loop from the hot path; a general rotated-chunk path preserves V2 bit-exactness for `nbi > 32` (guard `nbi <= 72` unchanged, status bit 1 on overflow).
   - Weight block = `raw_b96(w, 12*g)` + `raw_b32(ws, 4*(g/2))` (single 4-byte scale word); per-block math is `p/q/r/s` unpack (~14 ALU) + 4 `v_dot8` + cvt/mul/sub/fma.
   - **Shared W4 expert is streamed once** (not once per query): a compile-time-5-accumulator pre-pass loads `shared_down` row block once and folds all n queries' `sq`/`ss` activations into `float sh[5]`; reduced `sum32` results are handed to the routed `(q,j)` walk via `s_sh[5][8]` LDS (160 B). This removes 4 redundant 2.21 MB streams per call.
   - Result: `VGPR 39→31, SGPR 68→62, LDS 9,120→3,616 B, TEXT 3,896→3,444 B, 0 spills/0 scratch, 6→8 WGs/CU`.
   - Tradeoff (documented): the per-slot walk replays duplicate expert weight streams instead of grouping them by expert (expected ~0.8 duplicates per 15 random top-3 slots over 128 experts ⇒ ~+1.4 MB = ~+2 µs at 715 GB/s) in exchange for eliminating the per-owner routing/staging/barrier/dynamic-accumulator machinery (~3.3× fewer dynamic wave-instructions). The 15-slot total weight traffic is always ≤ 15 × 1.72 MB + 2.2 MB shared ≈ 28.0 MB, i.e. equal to the U=15 worst case.

2. **`TileV3` + `tile_v3_body` / `ob_hc_body` rewritten (shared by `tile_w4a4_v3`, `qb_store_v3`, `ob_hcpost_v3`):**
   - **64-block chunk (2 h-blocks per lane)** instead of 96 (3 h-blocks): enumerates lane blocks `lane+32m` in the same ascending order as V2's 96-chunk (`m=0,1` per chunk × 4 chunks for `nb=256`, with the tail guard for arbitrary `nb`, e.g. `nb=97`), so the per-accumulator FMA order is bit-identical for all `nb`.
   - `TileV3` = `uint4 x[5][64] + float xs[5][64] + float zt[5][8]` = **6,560 B** (was 9,600 B) → lifts the LDS occupancy cap from 6 to 9 WGs/CU so the VGPR-allowed **7 WGs/CU** is reached (`35/36 VGPR ⇒ 7 waves/SIMD`).
   - **Staging spread across all 4 waves**: `j = tid & 63`, `grp = tid >> 6` maps one 64-lane wave per token (grp 0 handles token 0 and, for M=5, token 4; grp 1→token 1; grp 2→token 2; grp 3→token 3), each guarded by `a.m > t` and using compile-time `a.row[t]` (no double descriptor select), loading 16 B codes + 4 B `scale_at_v3` (was 8 B `meta_at`) with no `w4_sched_fence()` serialization. Token counts >3 are compile-time unrolled per instantiation.
   - **Both h-block weight/scale loads are issued back-to-back before the fully-unrolled token dots**, so the two ~16 B weight loads overlap one HBM latency window; then `h=0,1` dots run with merged LDS scale reads (`ds_read2st64_b32` pairs emitted by the compiler).
   - `vj_dspark_qb_store_v3` and `vj_dspark_ob_hcpost_v3` use `V3_ENTRY7` (`__launch_bounds__(256, 7)`) → 35 VGPR, 0 spill (7 waves/SIMD). `tile_w4a4_v3` keeps `V3_ENTRY` (natural 36 VGPR, 0 spill, same 7 waves/SIMD).
   - **ob HC-post epilogue parallelized 4-way per row**: lanes `0..3` each own one residual stream `j = lane` (`p[j]`, `c[j]`, `c[4+j]`, `c[8+j]`, `c[12+j]`, and the four residual loads are broadcast), preserving the exact per-element operand and left-associative addition order (`q = c[j]*x + c[4+j]*y; q += c[8+j]*z3; q += c[12+j]*w4v; out = p[j]*z + q`). Reduced `z` values are handed over via `s.zt[5][8]` and the epilogue is a rolled loop over `t < a.m` (**9 loads + 1 store + 9 FP ops per token vs 24 loads + 4 stores + 36 FP ops**; ~4× fewer epilogue instructions) with one barrier between all residual loads and the four strided stores (makes the 4-lane load/store race-free on both GPU and the threaded CPU emulator).
   - Result: `tile 36V/96SGPR/6,560LDS/3,936B; qb 35V/73SGPR/6,560LDS/8,580B; ob 35V/72SGPR/6,560LDS/4,644B`, all `0 spills/0 scratch/0 flat`, epilogue global loads `70→42` static (`8→2` global stores in the ob epilogue), static ins `965→920 (ob)`, `1,644→1,566 (qb)`, `851→773 (tile)`, occupancy **6→7 WGs/CU** for all three.

3. **`vj_dspark_markov_step_v3` + host launch cap:**
   - Kernel: each 64-lane group now walks a strided row slice (`for r = wg*4+group; r < rows; r += gridDim.x*4`) and folds every row into its running winner with `head_merge`. `head_merge` is a total order on `(score, −id)` (including NaN handling and ±0 tie-break by lower id), hence associative/commutative, so folding rows inside a group gives the identical winning `(v, id)` as one row per group; each row's wave64 bias GEMV and `sum32(z + shfl_xor(z,32,64))` arithmetic is unchanged. `bias_out[r]`, `me_out` and `out_next` are bit-identical.
   - Last-WG partial fold reads each 8-byte `(score, id)` partial with a **single `raw_b64`** load (`pr = raw_b64(part, 8*p); score = pr; id = pr>>32`) instead of two 4-byte loads — one loop iteration for `nwg ≤ 256`.
   - Host (`core/vm_engine.cpp`): caps the grid at **`min((rows+3)/4, 240)` WGs** (240 WGs × 4 waves = 16 waves/CU; each group processes ~11.4 rows for `rows=10944`). This cuts the same-address arrival atomics from **2,736 → 240 (11.4×)** and the last-WG partial fold from 11 dependent iterations to 1. Test shapes (`rows=13 → 4 WGs`) are unchanged.
   - Result: `VGPR 26 / SGPR 62 / LDS 4,132 B / TEXT 7,228 B`, 0 spills, 4 atomics static (same ACQ_REL semantics kept — required for `part[]` visibility before/after the counter), `nwg ≤ 240` proven ≤ `(vocab+3)/4` buffer capacity since `rows ≤ vocab`.

### 3.2 `core/vm_engine.cpp`
One hunk in the `vj_dspark_markov_step_v3` binding (`dsp->grid_x` cap at 240 WGs, `uint32_t` work-item count preserved for the ABI/preflight `grid_x % wg_x == 0`). Syntax-checked with the exact `build.ninja` compile flags (`g++ -std=c++17 -Wall -Wextra -Wpedantic -fopenmp -fsyntax-only …`, **rc=0**).

---

## 4. Exact ISA / VGPR / LDS / occupancy BEFORE vs AFTER

Compiled with the CMake-exact command `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I <repo>`; BEFORE = live `9b2986e1…`, AFTER = staged `db6fb645…` (59,816 B; 8 kernels, 8,527 static instructions, 45,628 B `.text`, `lds_dword=0`). Waves/SIMD = `min(10, 256 / ceil4(VGPR))`; WGs/CU = `min(waves/SIMD, floor(65536/LDS), 10)` (64 KiB LDS/CU; 256 threads = 4 waves/WG).

| Kernel | VGPR B→A | SGPR B→A | LDS B→A (B) | waves/SIMD B→A | **WGs/CU B→A** | TEXT B→A (B) | spills |
|---|---:|---:|---:|---:|---:|---:|---|
| `vj_dspark_moe_down_v3_batch` | 39 → **31** | 68 → 62 | 9,120 → **3,616** | 6 → **8** | **6 → 8** | 3,896 → **3,444** | 0 → 0 |
| `vj_dspark_qb_store_v3` | 36 → **35** | 73 → 73 | 9,600 → **6,560** | 7 → 7 | **6 → 7** | 9,192 → **8,580** | 0 → 0 |
| `vj_dspark_ob_hcpost_v3` | 35 → **35** | 74 → 72 | 9,600 → **6,560** | 7 → 7 | **6 → 7** | 4,884 → **4,644** | 0 → 0 |
| `vj_dspark_markov_step_v3` | 18 → 26 | 50 → 62 | 4,132 → 4,132 | 10 → 9 | 10 → 9 (grid 2,736 → **240** WGs; 16 waves/CU) | 7,020 → 7,228 | 0 → 0 |
| `vj_dspark_tile_w4a4_v3` (shared body) | 36 → 36 | 100 → 96 | 9,600 → **6,560** | 7 → 7 | **6 → 7** | 4,540 → **3,936** | 0 → 0 |
| `vj_dspark_f32_v3_batch` (untouched) | 21 → 21 | 48 → 48 | 8,320 → 8,320 | 10 → 10 | 6 → 6 (LDS) | 7,512 → 7,512 | 0 → 0 |
| `vj_dspark_moe_gu_v3_batch` (untouched) | 48 → 48 | 76 → 76 | 8,960 → 8,960 | 5 → 5 | 5 → 5 | 4,548 → 4,548 | 0 → 0 |
| `vj_dspark_attention_v3_batch` (untouched) | 62 → 62 | 33 → 33 | 0 → 0 | 4 → 4 | 4 → 4 | 4,616 → 4,616 | 0 → 0 |

Selected op counts (static, both M=3/M=5 paths where present; see `logs/isa_metrics_before_after.json`):
- down: `s_barrier` 3→2, `ds_*` 21→42 (compacted LDS reads replace per-row compaction ALU), `buffer/global load` 12→21 (per-row weight + scale stream; the routed ALU body shrank from ~66 to ~22 ops/block and the per-owner route mask/accumulator/`ds_bpermute` reduction disappeared from the dynamic path).
- tile/qb/ob: `v_dot8` 96→64 static (per-chunk 3 h → 2 h; dynamic block count per lane is unchanged at 8, ×5 tokens = 40 dot-groups), `s_waitcnt` 122→98 / 140→118 / 127→116, `ds_*` 104→82 / 107→85 / 74→92 (ob gains paired scale reads + 4-lane epilogue loads), ob `buffer/global load` 70→42, ob `global store` 8→2 (in the epilogue path).
- markov: VGPR 18→26 (row-slice loop state), `global_atomic_add` count static unchanged (4) but the **dynamic** count per launch drops 2,736→240; last-WG partial loads drop `2×11` → `1` per thread.

Audit (`logs/audit_final.log`, diagnostic-only): unchanged baseline category for terminal-drain flags on early-return paths (`f32`, `gu`, `down`), `tile/qb/ob` audit `DRAIN OK, 0 hazard`, markov `0 flags`. The fail-closed strict gate (`--max-vgpr 64 --max-lds 9600`, 0 spills/0 scratch/0 flat/0 `s_bfe_i64`/ISA deny list) is **rc=0** (`logs/gate_final.log`).

**Compiler-flag note:** `-mllvm -disable-machine-licm` was evaluated; it produces `VGPR 17/44/31/37/37/38/63/25` vs the CMake-exact build's `21/48/31/36/35/35/62/26`, pushing tile/qb/ob to 37/37/38 VGPR (40-register granule → 6 waves/SIMD, losing the 7-wave bin). The staged object therefore uses the CMake-exact command above (identical to `build.ninja` and the live w76 build).

---

## 5. Verification (all fresh, offline)

- **Bit-exact CPU parity (`tests/test_ds41_dspark_ultra_v3_cpu.cpp`, `g++ -O2 -std=c++17 -ffp-contract=off -I . -I tests -pthread`, log `logs/cpu_parity_final.log`): PASS — all 8 lines**, including `ok moe_gu_v3 + moe_down_v3 bit-exact`, `ok tile_w4a4_v3 bit-exact`, `ok ob_hcpost_v3 bit-exact`, `ok qb_store_v3 dense + KV bytes bit-exact`, `ok markov_step_v3 embed+bias+argmax bit-exact` (covers BF16 / Q8Exact / Wave64 formats, `rowmap`, `bias_out`, `me_out`, argmax tie/corruption re-run and counter self-reset), plus wrong-sink negative control.
  - Note: the CPU emulator runs the 256 threads of a WG asynchronously; the ob epilogue's single barrier between residual loads and 4-lane stores is required there (and is race-free on GPU by the same dependency order).
- **Strict ISA gate (`logs/gate_final.log`, rc=0):** 8 kernels, 0 spills, 0 private segment, 0 flat ops, 0 `s_bfe_i64`, 0 denied ISA, `lds_dword=0`; all four targeted kernels `<= 36 VGPR`, `LDS <= 6,560 B` (limits 64 VGPR / 9,600 B unchanged).
- **`git apply --check` (`logs/patch_check.log`)**: **rc=0** against the current repo working tree. Applying the patch to private copies of the repo's `ops/kernels/vj_dspark_ultra_v3.hip` + `core/vm_engine.cpp` and rebuilding the kernel with the CMake-exact command reproduces the staged hsaco SHA-256 `db6fb64594b9e03d299bd79ff8c9b8cbc0117e5f75f7abd2af3382bc25d4db28` byte-for-byte. Caveat: another worker modified `core/vm_engine.cpp` during this session (mtime 21:26); the hunk was regenerated against that current copy, but if `core/vm_engine.cpp` changes again the one-line grid hunk may need a re-check.

---

## 6. Projected draft latency (offline model — NOT silicon)

Method: baseline times are the supplied live measurements (`moe_down 162.6`, `qb_store 85.6`, `ob_hcpost 75.4`, `markov_step 59.8` µs/call). The BEFORE model was validated against the issue-rate model (`1.035e11` wave-instructions/s = 60 CU × 1 wave64/cycle × 1.725 GHz): reconstructed down dynamic ≈ 16.6M wave-instr ⇒ 161 µs vs measured 162.6 µs. AFTER projects the reduced dynamic wave-instruction count and floors at the 715 GB/s HBM2 stream:

| Kernel (3 calls in M=4 / 3-step fixture; 5 for M=5) | BEFORE µs/call | Projected AFTER µs/call | Projected saving / call | Projected saving (3 calls) |
|---|---:|---:|---:|---:|
| `vj_dspark_moe_down_v3_batch` (3×) | 162.6 | **42–60** (issue ≈ 32 µs, HBM floor 39.2 µs) | 103–121 µs | **0.31–0.36 ms** |
| `vj_dspark_qb_store_v3` (3×) | 85.6 | **48–58** (tile ≈ floor 33 µs + block-store tail + stamp) | 28–38 µs | **0.08–0.11 ms** |
| `vj_dspark_ob_hcpost_v3` (3×) | 75.4 | **40–50** (floor 33 µs; ~925 instr/wave vs ~2,830) | 25–35 µs | **0.075–0.105 ms** |
| `vj_dspark_markov_step_v3` (3× / 5×) | 59.8 | **18–26** (atomics 2,736→240, fold 11→1 iter, work ≈ 6 µs) | 34–42 µs | **0.10–0.13 ms** (5-step: 0.17–0.21 ms) |
| **Top-4 total** | **383.4 µs/call-sum → 1.151 ms (3 calls) / 1.238 ms (5 steps)** | **~148–194 µs → 0.44–0.58 ms** | — | **0.57–0.70 ms (3 calls) / 0.65–0.78 ms (5 steps)** |

- **Projected DSpark GPU total:** `2.688 ms → ~1.99–2.12 ms` (M=4 / 3-step fixture) and `~2.78 → ~2.00–2.13 ms` for the M=5 / 5-step variant. Conservative-side estimate (`−0.45 ms`) is `2.24 ms`; aggressive-side (`−0.70 ms`) is `1.99 ms`.
- **Honest note on the `<= 1.6 ms` target:** the top-4 kernels sum to only `1.151–1.238 ms` today, so even zeroing all four would leave `1.45–1.54 ms` of other kernels (`moe_gu 0.363`, `woa_w4 0.219`, `attention 0.204`, `hc_pre 0.195`, `qkv_dense 0.118`, `hc_post_ar 0.096`, `tile_w4a8 0.079`, `router 0.053`, `qkv_norm 0.047`, `f32 0.044`, `tile_norm 0.040`, `woa_prep 0.032`, `tile_quant 0.020`, `confidence 0.017`, …). Reaching `<= 1.6 ms` therefore also requires the parallel worker tasks on GU/attention/woa/hc/head kernels plus the remaining ~5–6 µs/packet stamp/dispatch overhead across 53–55 packets. The one remaining intra-kernel floor in our scope is the markov TP mailbox exchange (2× `__threadfence_system` + 2 PCIe peers per step; preserved bit-for-bit/fail-closed for the epoch/timeout contract).
- **Sensitivity:** each fewer distinct routed expert / duplicate pair moves down by ≈ `1.72 MB / 715 GB/s = ±2.4 µs`; the per-slot walk pays the duplicate stream (+~2 µs expected) rather than the ~100 µs of removed per-owner machinery. If live `qb_store`'s block-store tail is folded by a future worker, qb approaches the same 40–50 µs band as ob.

---

## 7. Patch map

`dspark_down_qb_markov.patch` (2 files, 44,125 B, `git apply --check` rc=0):
1. `ops/kernels/vj_dspark_ultra_v3.hip` — replaces the repo's current (pre-w76) 943-line source with the post-w76 + optimized 1,130-line source:
   - new `V3_ENTRY7` / `V3_ENTRY8` launch-bound macros (both CPU-emu and device branches),
   - new `raw_b32` / `scale_at_v3` / `Cmp4` / `q3_compact` / `q3_dot_c` helpers,
   - rewritten `vj_dspark_moe_down_v3_batch` (+ `down_routed_row`),
   - rewritten `TileV3` (64-block, 6,560 B, `zt[5][8]`), `tile_v3_body`, `ob_hc_body`,
   - `vj_dspark_markov_step_v3` strided row-slice loop + single-`raw_b64` partial fold,
   - unchanged `f32_v3`, `moe_gu_v3`, `attention_v3`, and `kernargs`/ABI layout (all 8 kernarg sizes identical: `vj_dspark_ultra_v3.kernargs` untouched).
2. `core/vm_engine.cpp` — one hunk: `vj_dspark_markov_step_v3` `grid_x` capped at 240 WGs (`min((rows+3)/4, 240) * 256` work-items).
