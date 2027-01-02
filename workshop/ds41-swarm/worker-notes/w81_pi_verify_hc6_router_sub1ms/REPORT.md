# W81 — `vj_verify_macro_router` + `vj_verify_pmc_hc6`/`pre6` offline gfx906 rework

**Strictly offline.** Only CPU, `hipcc` (TheRock 7.12, `--offload-arch=gfx906`), Python and
`llvm-objdump` were used. No `/dev/kfd`, no `gpuq`, and no file under
`/srv/dev-bulk/vj-ds41-swarm/repo` was modified. Everything is staged in this directory.

Deploy `hsaco/vj_ds41_verify_macro_router.hsaco`, `hsaco/vj_ds41_verify_pmc_hc6.hsaco` and
`verify_hc6_router_sub1ms.patch` together: the host patch changes the launch grids for both
objects (and both kernels fail closed on the old grids, publishing nothing if paired with a
stale host).

## 0. Deliverables and hashes

```
6d92a8896a9f641e03a380e281a30b0a6cd81cc4bf323d2a983f0e90c570c588  20560  vj_ds41_verify_macro_router.hsaco
26dbe55d5ea182a58c58e852b0508615a2420e6b06fcd07e0a0bcbee5476a5ca  33872  vj_ds41_verify_pmc_hc6.hsaco
```

* `hsaco/*.hsaco`, `SHA256SUMS` (sha256 / bytes / name, 3 columns)
* `verify_hc6_router_sub1ms.patch` — `git apply --check` passes against the current repo tree
* `cpu_parity.cpp` (+ `logs/cpu_parity.log`), `logs/gate_full.log`, `logs/repo_cpu_tests.log`
* `stage/` — patched sources used to build every object; `isa/` — BEFORE/AFTER disassembly;
  `build_one.sh` / `gate.sh` — reproduction scripts

## 1. `vj_verify_macro_router` — 54.3 µs/call → structured for the 15 µs class

### 1.1 What the shipped object actually does (root cause)

BEFORE = `repo/build-gpu/hsaco/vj_ds41_verify_macro_router.hsaco` (the live `2.172 ms` object;
40 VGPR / 72 SGPR / 10,544 B LDS / 16,152 B text, 0 spills). Live shape: E=136 experts,
M=6 tokens, dim=5120, BF16 W 1.39 MB/call, FP32 X 120 KB/call, logits_stride 384.

1. **Grid = 136 WGs × 1 expert row each** (`fold_gu`: `grid_x = n_experts * 256`). On 60 CUs
   that is 136 WGs (544 waves) with an uneven 2–3 WG/CU split, and every WG is a *whole* row.
2. **Redundant X traffic**: each of the 136 WGs reads all six 20 KB FP32 token rows from L2
   (the x dot itself is only `136×5120×2 B = 1.39 MB` of weights). Requested L2 traffic is
   `136 × (10 KB W + 6 × 20 KB X) ≈ 17.7 MB` per call (16.3 MB of it repeated X).
3. **Serialized token waves**: the four Wave64s of a WG split tokens as `w, w+4, …`, so at M=6
   waves 0/1 execute **two tokens serially** (`for m = wave; m < M; m += 4`) — the critical
   path is two full 10-chunk dot passes back to back.
4. **Unpinned 2-chunk loop**: the ISA showed `global_load … ; s_waitcnt vmcnt(2/1/0)` inside
   each 2-chunk step (4 x + 2 LDS weight loads interleaved with 16 FMAs) — LLVM put a memory
   wait behind every load group instead of keeping the batch in flight.
5. **10 KB weight staging in LDS** (`U4 weights[640]`) forced `nwg == n_experts`: no tiling,
   plus a `__syncthreads()` before the dot and 136 arrival atomics on one line.
6. **Last-WG tail**: 6-token half-wave Top-6 with 5 serialized cached-sigma → bias chunk loads
   (one `global_load … glc slc; s_waitcnt vmcnt(0)` per chunk), winner raw load, schedule build.

### 1.2 New kernel (staged `ops/kernels/vj_ds41_verify_router_onepass.hip`, `macro_grid_wgs` in `…onepass.hpp`)

* **Tile: one Wave64 per expert row, 4 rows per WG × a token pair** →
  `grid = ceil(E/4) * ceil(M/2)` WGs = **102 WGs at E=136, M=6** (204 at M=12).
  Each of the 4 waves (`wave = readfirstlane(tid>>6)`) owns one row; the two tokens of the
  pair are computed by every wave with two accumulators (`acc0/acc1`, one FMA chain each).
* **LDS-staged two-token X slices, shared by all four waves**: `float xs[2 × 1024]` = 8,192 B
  (`kMacroSlices=2` chunk-iterations × 512 floats per token, token 1 at +1024 words). All 256
  threads cooperatively copy the slice pair with one `float4` per thread and token (the
  swizzled `lo = jq*512 + (qq&1)*256 + 4*(qq>>1)` layout makes both per-lane `ds_read_b128`
  conflict-free). A slice is fetched once per **four** rows (4× less X L2 traffic) and each
  loaded weight chunk is reused across **both** tokens (2× less W traffic):
  **requested traffic 17.7 MB → 8.16 MB** (W 4.08 MB + X 4.08 MB).
* **`macro_slice<0/1>`**: keeps the exact reference chain `c = lane + 64*i` ascending,
  eight ordered `fmaf`s per chunk (`dot4` on `w.x,w.y` with the low quad and `w.z,w.w` with the
  high quad), then the same `xor32..1` Wave64 reduction. Out-of-range dim tails and row
  padding are read from clamped addresses and skipped by `c < n8`, so the staging/weight loads
  are branch-free while every FMA chain stays bit-exact.
* **Pinned batches**: the two token-shared weight `U4`s are issued together with the two
  cooperative X loads (`batch_barrier()` = `__builtin_amdgcn_sched_barrier(0)` between loads
  and FMAs). The final ISA issues all four `global_load_dwordx4` back to back, then the
  `ds_write`s / barrier / 32 ordered FMAs: **5 memory rounds per WG** (10 slices / 2) instead
  of the old per-token serialized waits. Loop counter `s_add 0x2000` (2×1024 floats) confirms
  5 batches.
* **Top-6 tail**: cached-sigma half-wave path (E≤192) now processes **two chunks per round**
  (`c += 2`, `ka/kb` guarded loads) — 3 rounds instead of 5 for E=136, single `make_key` copy,
  shift-register retains all ≤6 keys (verified bit-exact in CPU parity), then the unchanged
  `SortNet<6>` + `merge_stage<1..16>` + ordered `readlane` fold + raw-cache read.
* **Schedule workspace** reuses the dead `xs` LDS region (`schedule(packet, ids, xs)`), which
  also removes the old separate `weights` 10 KB buffer: static LDS 10,544 → **8,484 B**.

### 1.3 BEFORE vs AFTER

| object / symbol | grid (M=6) | VGPR | SGPR | LDS B | TEXT B | spills | FLAT | strict gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| BEFORE repo build-gpu | 136 WGs (1 row/WG) | 40 | 72 | 10544 | 16152 | 0 | 0 | PASS (live 2.172 ms) |
| **AFTER staged** | **102 WGs (34×3; 4 rows × 2 tokens)** | **40** | 72 | **8484** | 16240 | **0** | **0** | **PASS** |

(W77's earlier 34-WG baseline was 48 VGPR / 2352 B LDS / 19,976 B text at the live 2.611 ms —
the delivered W79-style cached-sigma object above was the 2.172 ms anchor.)

Mismatched launchers return immediately (`if (nwg != macro_grid_wgs(a.n_experts, a.M)) return;`);
`fold_gu` now sets exactly that grid and `tools/vj_bench_verify_macro_fuse.cpp` uses the same
helper. The non-macro `vj_ds41_verify_router_onepass_m12` object rebuilds byte-metadata
identical to the baseline (45 VGPR / 4 B LDS / 16,776 B text) and is untouched.

## 2. `vj_verify_pmc_hc6` / `vj_verify_pmc_pre6` — clean-grid row-tile rewrite

### 2.1 Empirical constraints from earlier waves

* Legacy `vj_verify_hc_collapse_v2` (M=6) was measured at 27.45 µs/call with 92.9 % TCC hit;
  W57C's M=12 audit showed `46.4 MiB / 43.16 µs ≈ 1.1 TB/s` of L2 sector service, i.e. these
  HC projections are **L2-traffic bound** (only ~2.4 MiB of the 23 MiB request stream is
  unique: 24 rows × 80 KiB `hc_fn` + M × 80 KiB FP32 `hc`).
* `task-1800` showed both failure modes to avoid: Astra #7's `13×M = 78`-WG object with
  `staged[5][256]` = 20,592 B LDS (occupancy cliff, live 1.281/1.158 ms) and DeepSeek #7's
  `45 active / 33 idle` block with R=2,T=2 and `#pragma nounroll` (live regression to
  1.682/1.370 ms: fewer WGs, 33 idle blocks, and 20 exposed memory waits).
* The DS7 `R=2,T=2` tile (36 dot blocks) spills 12–160 B at 40 VGPR as soon as two K steps
  are pinned; R=2,T=1 fits 3-step pins at 34–39 VGPR, R=3,T=1 fits at 33 VGPR and lands on a
  **perfect 60-WG grid** at M=6.

### 2.2 New PMC M≤6 kernel (staged `vj_ds41_verify_hc_collapse_v2.hip`, geometry in `vj_ds41_verify_ar_post_split.hpp`)

Geometry constants (shared by kernel and host):

```
kPmcRows = 3, kPmcToks = 1, kPmcBatch = 1, kPmcX2Batch = 5
kPmcRowGroups = 24/3 = 8          // each block: 3 HC rows for one token
kPmcBlocks    = 8 + 1 + 1 = 10    // + 1 x2 block + 1 collapse block per token
kPmcArrivals  = 8 + 1 = 9         // 8 row-group blocks + x2 block per token
grid = kPmcBlocks × M = 10 × 6 = 60 WGs at M=6 (1 WG/CU, zero idle blocks)
```

* **Role mapping by `blockIdx.x` (no idle blocks, no linear-index division):**
  `bx < 8` → 3-row dot block (`r0 = 3*bx`) for token `m = blockIdx.y`; `bx == 8` → dedicated
  `x2 = Σ hc[m]²` block; `bx == 9` → collapse/RMS/emit block for that token (`return` if
  `m >= M`, unreachable since `gridDim.y == pmc_grid_y(M) == M`).
* **Bit-exact dot tile:** each block accumulates `d[3][1][4]` (12 VGPR) with the exact
  reference chain `j=0..3`, `off = 0,1024,…,19456` ascending, `fmaf(x, w, d)`. `batch_barrier()`
  pins the one `x` load and the three row weight `float4` loads together; the final ISA shows
  the four `global_load_dwordx4` back to back (offsets 0 / `0x14000` / `0x28000` = rows 0/1/2),
  then 12 ordered FMAs, then `s_add 0x1000` / `s_cmpk` → **20 clean rounds**, 4 loads/round
  (15.36 MB total dot traffic vs 17.3 MB in the old 13×M PMC object). `partial()` keeps the
  `(a0+a1)+(a2+a3)` lane fold, the `xor32<16..1>` swizzle tree and `ordered8` of 8 half-wave
  partials, then one `__syncthreads()` and a single `finish(red)`.
* **Dedicated x2 block:** identical chain over a single token with `kPmcX2Batch=5` pinned
  `float4` loads → 4 rounds; no `if (!r)` predication in any row loop (the old Astra object
  carried the q accumulators inside row 0's loop).
* **Arrival protocol:** each of the 9 blocks writes its `row[m].dot[]` / `row[m].x2`, then
  `__threadfence()` and `atomicInc(arrivals + m, kPmcArrivals-1)`; the unique 9th arrival
  (`old == 8`) wraps the counter back to 0 and runs the unchanged `sinkhorn()` on 32 lanes
  after a second barrier + `__threadfence()`. Because `kPmcToks = 1`, there is no per-token
  loop, no idle block and no cross-token counter coupling; the protocol is verified in CPU
  parity with shuffled arrival order.
* **Collapse/RMS/emit block (both `Pre=false` and `Pre=true`):** 5 k iterations (`i = tid*4 +
  k*1024`, ascending) with the four HC plane `float4` loads pinned before the `sp::collapse` /
  `vjf::hc_verify_collapse` expression, `raw[k*256]` written to the existing scratch `raw`
  plane (no 20 KiB LDS image), `reduce(q)` → `inv = 1/sqrtf(x2/D + norm_eps)`, then all five
  collapsed quads are fetched in one pinned batch and the five `emit4` calls are fully
  unrolled (identical `f2bf` / Q8 / Q8_1 / scale/sum math, bit-exact). Static LDS is only
  `red[3][8]` + `inv` + `won` = **104 B**.
* **Fail-closed grid check:** `if (gridDim.x != sp::kPmcBlocks || gridDim.y != sp::pmc_grid_y(a.M) || !a.M) return;`.
  The M=12 build (`VJ_VERIFY_M12`) keeps the existing DS7 PMC branch and `kSuperBlocks` grid
  (source-consistent, see §3); the legacy non-PMC branches are untouched.

### 2.3 BEFORE vs AFTER

BEFORE = `repo/build-gpu/hsaco/vj_ds41_verify_pmc_hc6.hsaco` (Astra #7 object, the live
1.281 / 1.158 ms anchor; note it **fails** the repo gate on 20,592 B LDS). The repo *source*
(DS7 45-active / 33-idle version) was the one that regressed live to 1.682 / 1.370 ms; it had
37 VGPR / 136 B LDS / 7,340 / 7,172 B text.

| object / symbol | grid (M=6) | VGPR | SGPR | LDS B | TEXT B | spills | FLAT | strict gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BEFORE build-gpu `hc6` | 13×6 = 78 WGs (18 CUs double-loaded) | 40 | 78 | 20592 | 6216 | 0 | 0 | FAIL `lds>12288` |
| BEFORE build-gpu `pre6` | 13×6 = 78 WGs | 39 | 76 | 20592 | 5940 | 0 | 0 | FAIL `lds>12288` |
| BEFORE repo source (DS7) | 13×6 = 78 WGs, 45 active / 33 idle | 37 | 77/81 | 136 | 7340/7172 | 0 | 0 | PASS (live regression) |
| **AFTER `hc6`** | **10×6 = 60 WGs (perfect 1 WG/CU, 0 idle)** | **33** | 78 | **104** | 13872 | **0** | **0** | **PASS** |
| **AFTER `pre6`** | **10×6 = 60 WGs** | **33** | 78 | **104** | 13696 | **0** | **0** | **PASS** |

Gate command (repo `tools/vj_strict_gate.py`, repo `build-gpu` `vj_isa_scan` / `vj_hsaco_gate`,
repo `vj_ds41_verify_pmc.abi` / `verify_macro.abi` maps, `--max-vgpr 40 --max-lds 12288`):
see `logs/gate_full.log` — AFTER: `vj_verify_macro_router` 40 VGPR / 8484 LDS / 16240 text,
`vj_verify_pmc_hc6` 33 / 104 / 13872, `vj_verify_pmc_pre6` 33 / 104 / 13696, `lds_dword=0`,
0 spills, 0 FLAT, 0 `s_bfe_i64`, wavefront 64. Router `MUL32=2` is the same allowed scalar
pair as the baseline.

### 2.4 Honest performance expectation (not a live measurement)

These are static, not measured. The router's requested L2 traffic falls 17.7 → 8.16 MB
(2.2×), the serial 2-token waves and per-chunk waits are gone (5 pinned rounds, 102 WGs), and
the top-6 gather is 3 rounds — so 54.3 µs/call should drop by roughly the latency/tail share
plus the traffic reduction (a 0.4–0.6 ms / 40-call range is the defensible projection).

For `pmc_hc6` / `pmc_pre6` the picture is tighter and worth stating plainly: only ~2.4 MiB of
each call's request stream is unique, and the earlier rocprof evidence (92.9 % TCC hit) puts
the effective L2 sector service at ~1.1 TB/s. With the 40-VGPR cap the smallest register-tile
traffic we could realise without spills is ~15.4 MB (R=3,T=1; R=2,T=2 spills even at B=1,
and higher-R/T tiles exceed 40 VGPR), which puts a ~14 µs floor on the dot phase under that
bandwidth figure. The new kernel does remove the measured pathologies: 60 perfectly balanced
WGs (no 78-WG double-load, no 33 idle blocks), 104 B LDS (no 20.5 KB cliff), 20 clean pinned
rounds (4 loads each, no compiler-interleaved waits), 9 arrivals/token instead of 13, no
folded-row x2 ALU, a 6-round collapse/emit path, and the same 32-lane Sinkhorn tail. We
therefore expect a solid single-object win over both the 1.281/1.158 ms live object and the
regressed DS7 object, but we do **not** claim the 0.90 ms pair target is met without a live
A/B — if the coordinator measures the L2 ceiling lower than ~1.1 TB/s, a further step would
need either a 48-VGPR waiver for an R=2,T=2 B=1 tile or splitting the collapse/RMS epilogue
out of this dispatch.

## 3. Host / dispatch / source-consistency changes

`verify_hc6_router_sub1ms.patch` touches exactly:

* `ops/kernels/vj_ds41_verify_router_onepass.hpp` — `kMacroRowsPerWg=4`, `kMacroTokPerWg=2`,
  `kMacroSlices=2`, `kMacroTokFloats=1024`, `macro_grid_wgs(E, M)` (shared host/kernel grid).
* `ops/kernels/vj_ds41_verify_router_onepass.hip` — the staged-LDS 4×2 macro dot, clamped
  branch-free staging, `macro_slice<JJ>`, 2-chunk cached-sigma half-wave top-6, reuse of `xs`
  as schedule workspace. Non-`VJ_MACRO_ROUTER` paths unchanged.
* `ops/kernels/vj_ds41_verify_ar_post_split.hpp` — `kPmcRows/kPmcToks/kPmcBatch/kPmcX2Batch`,
  `kPmcRowGroups`, `kPmcBlocks`, `kPmcArrivals`, `pmc_grid_y(M)`.
* `ops/kernels/vj_ds41_verify_hc_collapse_v2.hip` — new `#if VJ_VERIFY_PMC && !VJ_VERIFY_M12`
  branch; `#elif VJ_VERIFY_PMC` keeps the DS7 M12 branch; legacy `#else` untouched.
* `core/ds41_verify_macro.hpp` — `fold_gu` uses `macro_grid_wgs(a.n_experts, a.M) * kThreads`
  and forces `grid_y = 1`.
* `core/ds41_dispatch_hot.cpp` — both PMC HC launch sites (`pack(… CombinedArgs …)` split tail
  and `kTagHcPreFused`) use `(M <= 6 ? kPmcBlocks : kSuperBlocks)` blocks and
  `pmc_grid_y(M)` rows only when `pmc && M <= 6`; `super`/`sol`-non-PMC and M>6 paths keep
  their previous grids.
* `tools/vj_bench_verify_macro_fuse.cpp` — fused router launched with `macro_grid_wgs(E, M)`.
* `tools/vj_bench_verify_pmc_kill.cpp` — PMC arm uses `kPmcBlocks` / `pmc_grid_y(m)` for m≤6.

Checks performed on the staged host/tool tree:
* `g++ -std=c++20 -fsyntax-only` on staged `core/ds41_dispatch_hot.cpp` (with staged headers
  first) and on a TU including staged `core/ds41_verify_macro.hpp`: clean.
* Same syntax check on both staged bench tools (with TheRock HIP headers): clean.
* Non-deliverable rebuilds from the patched sources keep the untouched paths identical:
  `vj_ds41_verify_hc_collapse_v2` 28 VGPR / 72 B / 11,420 B text (baseline 28 / 72 / 11,420),
  `_m12` 28 / 72 / 11,428 (identical), `vj_ds41_verify_router_onepass` 48 / 100 / 13,332
  (identical), `_m12` 45 / 4 / 16,776 (identical). `vj_verify_pmc_hc12`/`pre12` rebuild from
  the existing DS7 M12 branch (37 VGPR / 136 B LDS / 14,592 B text, 0 spills).

## 4. CPU bit-exact parity and evidence logs

`cpu_parity.cpp` (built `-ffp-contract=off`, run on CPU only — `logs/cpu_parity.log`):

* **Router** — emulates the new kernel's block role mapping, clamped LDS staging indexing and
  `macro_slice<0/1>` reads, per-lane `c = lane + 64*i` chunk order, the `xor32..1` Wave64
  reduction, cached `sqrtsoftplus` store, the two-chunk shift-register half-wave Top-6 and the
  uncached 64-lane fallback. Compared bit-for-bit (logits, ids, weights) against
  `vj_ds41_verify_router_onepass_cpu_run` for: E=136 M=2..12 dim=5120; ties/duplicate weight
  rows (M=6 and M=12); dim=1024, 520 (non-multiple-of-512 tail), 256; E=192 cached (stride
  384) and uncached (stride 300); E=384 uncached. All exact. Host/kernel grid formula asserts
  (`macro_grid_wgs(136,6)=102`, `(136,12)=204`, `(136,2)=34`, `(384,6)=288`) pass.
* **HC `hc6`/`pre6`** — for M=2..12 at the new geometry (R=3, T=1, B=1, B2=5, 10 blocks/token,
  9 arrivals/token): verifies every launched block has a live role (zero idle), every
  (row, token) dot is covered exactly once, the arrival counter produces exactly one last
  arrival per token and resets to 0 under shuffled arrival order; compares dot (full reference
  chains on 256 threads, 24 rows × M tokens, plus sampled tile-order blocks), `x2` (B2=5),
  collapse element order for `Pre=false` and `Pre=true`, per-thread accumulator sums, the
  ordered8 RMS reduction, and Sinkhorn pre/post/comb against the repo host encoder
  `vj_ds41::hc_split_sinkhorn` — all bit-exact.

Repo CPU tests rebuilt against the staged headers (`logs/repo_cpu_tests.log`):
`test_ds41_verify_router_onepass_cpu` PASS, `test_ds41_verify_macro_fuse_cpu` (M2–12 macro
replay + one-bit controls rejected), `test_ds41_verify_sol_v2_cpu` PASS,
`test_ds41_verify_m12_cpu` PASS. (`test_ds41_verify_pmc_kill_cpu` still needs the full
`vm_ds41_dispatch.cpp` host link as noted in W77; its HC/GU math coverage is in
`cpu_parity.cpp`.)

### Acceptance checklist for the coordinator (live)

1. Apply `verify_hc6_router_sub1ms.patch`, rebuild the two HSACO objects (router default flags;
   `vj_ds41_verify_pmc_hc6` with `-DVJ_VERIFY_PMC -mllvm -disable-machine-licm`) and the host
   binary together. Verify the router's `a.count` self-reset across repeated launches.
2. Bit-exact refs to check: router `logits` (including cached sigma range `stride+E..`) and
   `ids`/`weights`/`k_eff` + compact/burst GU schedule bytes; HC `row[].dot/x2`, `pre`/`post`/
   `comb`, scratch `raw` (informational) and `y/ybf16/yq8/yq8s/yq1` bytes.
3. A/B `vj_verify_macro_router` and `vj_verify_pmc_hc6`/`pre6` separately against the current
   objects on identical inputs; compare positive-time samples (M=2..6 and M=12 for the router,
   M=4/5/6 and M=12 for HC so the unchanged `hcs12` path is covered).
