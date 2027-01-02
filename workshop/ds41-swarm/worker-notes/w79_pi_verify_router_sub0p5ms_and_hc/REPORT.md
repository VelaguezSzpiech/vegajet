# W79: verify router / PMC HC6 / micro RMS — offline gfx906 (MI50) kernels

**Strictly offline.** Only CPU, compilers and Python were used. No `/dev/kfd`, no `gpuq`,
and no file in `/srv/dev-bulk/vj-ds41-swarm/repo` was modified. Everything is staged here.

Deploy `hsaco/*.hsaco` and `verify_router_hc_sub0p6ms.patch` together. The router and PMC
objects keep their existing host grids/ABIs; the micro RMS object requires the host
`d.grid_x = 8*256` change in the patch (the kernel still falls back to the old grid when
`gridDim.x != 8`, but the old object must never be launched with the new 8-WG grid).

## 1. Results (offline gate; live GPU timing was not available)

| object / symbol | grid BEFORE (M=6) | grid AFTER (M=6) | VGPR | SGPR | LDS B | TEXT B | spills | strict gate |
|---|---|---|---|---|---|---|---|---|
| `vj_verify_macro_router` BEFORE | 136 WGs (136×256T) | same | 40 | 66 | 12592 | 11392 | 0 | FAIL `lds=12592>12288` |
| **`vj_verify_macro_router` AFTER** | 136 WGs | **136 WGs (unchanged)** | **40** | 72 | **10544** | **16152** | **0** | **PASS** |
| `vj_verify_pmc_hc6` BEFORE | 13×6 = 78 WGs | same launch | 40 | 78 | 20592 | 6216 | 0 | FAIL `lds=20592>12288` |
| `vj_verify_pmc_pre6` BEFORE | 13×6 = 78 WGs | same launch | 39 | 76 | 20592 | 5940 | 0 | FAIL `lds=20592>12288` |
| **`vj_verify_pmc_hc6` AFTER** | 78 launched | **45 active WGs** (36 dot + 3 x2 + 6 collapse; 33 idle exit) | **37** | 77 | **136** | **7340** | **0** | **PASS** |
| **`vj_verify_pmc_pre6` AFTER** | 78 launched | **same 45 active pattern** | **37** | 81 | **136** | **7172** | **0** | **PASS** |
| `vj_ds41_micro_rms` BEFORE | 1 or 2 WGs × M = 6/12 WGs | — | 24 | 40 | 0 | 1912 | 0 | PASS |
| **`vj_ds41_micro_rms` AFTER** | — | **8 WGs × M = 48 WGs** (single: 8 groups; pair: 4+4) | **23** | 46 | **0** | **2032** | **0** | **PASS** |
| `vj_ds41_micro_aux` AFTER | 1 WG × M = 6 WGs | unchanged 6 WGs | 27 | 44 | 0 | 2732 | 0 | PASS (unchanged kernel) |

All three staged objects pass `tools/vj_strict_gate.py` with the repository manifest/ABI
limits (`gate_full.log`): `lds_dword=0`, `flat=0`, `s_bfe_i64=0`, no spills, wave64, and
each per-symbol `.text < 16 KiB` (object aggregate text: router 16152 B, HC 14596 B,
micro 4780 B). Router audit has `MUL32=2` (two 32-bit index multiplies in the scalar
output path; the dot and sorting loops have none). Router and HC audit report
`low_x4_per_wait` flags because the loops use short strided/per-iteration loads; the
audit commands exit 0 (the manifest does not use `--require-audit-pass` for these objects).

Before the column: the current repository objects already include Astra #7's first pass.
The older pre-Astra HC object had 41 VGPR / 8,304 B LDS; Astra's `staged[5][256]` change
pushed it to 20,592 B and the live measurement slowed from 1.176 to 1.281 ms.

## 2. Root cause of `vj_verify_macro_router` 2.611 ms (65.3 µs/call)

Live shape is M=6, `n_experts=136` (pack pruned 384→136 kept IDs), dim=5120, stride=384.
The old kernel launches 136 WGs × 256 threads. Each WG cooperatively stages one 10 KiB BF16
row in LDS, then its four waves split the six tokens (waves 0/1 own two tokens each; 2/3
own one), pack the GU Q8 activation images, and bump the agent-scope arrival counter.
The 136 arrivals are **not** the main cost (one L2 line, only 136 increments).

The dominant cost is the **single last-arriving WG's serial Top-6 tail**:

* Only that one WG runs Top-6 for all six tokens; the other 135 WGs (and 59 CUs) are idle.
  With four waves and six tokens, wave 0 processes tokens 0 **and 4 serially**, wave 1
  tokens 1 **and 5 serially**, waves 2/3 one token each.
* Per token, every lane re-reads 136 logits from L2 (`ld_l2_f32`, 3 chunks of 64) and
  recomputes `sqrtsoftplus = sqrt(log1p(exp(v/gate_temp)))` for every expert. On gfx906 the
  exact `log1pf/expf/sqrtf` sequence is ~150+ dependent FP instructions per evaluation. The
  critical wave performs 6 serial sqrtsoftplus chunk evaluations (2 tokens × 3 chunks), then
  **12 serial 64-lane bitonic merge stages** (2 tokens × 6 stages), plus the rescore L2
  load/divide/sqrt and normalization. A single SIMD with one wave and serial L2 loads has
  no latency hiding. Scaling old 34-WG (98.2 µs) → 136-WG (65.3 µs) only gave 1.5× for 4×
  the grid, confirming a large grid-independent serial tail.
* Static LDS was 12,592 B because both the M≤6 `Slot[37]` (`592 B`) and the M>6
  `Group[73]` (`~1,460 B`) schedule scratch were allocated next to the 10,240 B weight
  image, failing the repo's 12,288 B macro gate.
* The compute loop's `#pragma unroll 2` still let LLVM serialize the second chunk's x loads
  behind the first chunk's FMAs. Both GU Q8 layouts (`Q3 stripe` for routed experts and `W4
  nibble` for the shared expert) are consumed downstream, so packing both is required, not
  redundant; the redundant work was the M=6-tail nonlinear rescoring and serial 2-token
  waves, not `activations`.

### Router fix

1. **Move `sqrtsoftplus` off the last WG.** When `n_experts <= 192` and
   `logits_stride >= 2*n_experts` (live 136/384: uses offsets 136..271 inside the 384-float
   row; `logits[0..E-1]` bits are unchanged), each compute WG's lane 0 computes
   `sigma = sqrtsoftplus(v/gate_temp)` once for its `(expert, token)` pair and stores it
   after the logits row. 816 evaluations are now distributed across all 136 WGs instead of
   serialized on one wave. The old 64-lane path remains as the fallback when E>192 or the
   stride is too small.
2. **Half-wave (32-lane) cached-sigma Top-6.** Eight token slots (4 waves × 2 half-waves)
   cover M≤6 in **one round** (M=6 uses 3 waves × 2 tokens; M≤12 uses two rounds). Each
   32-lane half owns `ceil(E/32)≤6` experts per lane, so the same `SortNet<6>` + five
   xor16..1 DPP/swizzle merge stages produce the exact top-6 order; no `sqrtsoftplus` is
   executed here. Winner sigma is read from the cache, and the exact ordered left-fold
   normalization is preserved per half (branched `v_readlane` immediates; six live SGPRs).
   Key/tie order, `ids`, `weights`, `k_eff`, and the compact/macro schedule are bit-exact;
   CPU parity is below.
3. **Two-chunk overlapped dot loop.** Both chunks' 4 x-vector loads and 2 weight LDS reads
   are issued before the two ordered 8-FMA chains (`asm volatile("" ::: "memory")` blocks
   LLVM from sinking the second loads); the per-lane chunk order stays
   `c = lane, lane+64, ...`, with an odd-chunk scalar tail for arbitrary `dim`.
4. **Reuse the weight LDS as schedule workspace.** `Schedule::build_ws` and the macro
   schedule accept the completed `U4 weights[640]` buffer; the separate `Slot[37]` and
   `Group[73]` shared arrays are gone. Static LDS drops 12592 → 10544 B.
5. Opaque index `asm` prevents address VGPR pairs from being hoisted across the sort
   network; forcing `amdgpu_num_vgpr(40)` now gives 40 VGPR, 0 spills (the extra live
   pointers previously caused 4 spills at 41 VGPR).

**Offline projection:** 65.3 µs/call is dominated by the removed serial tail
(2× sqrtsoftplus chunk passes + 12 merge stages + serial L2 loads) and serialized compute
loads. The new kernel should land near the 15 µs/call class (0.60 ms/40); the coordinator's
live MRI is required to confirm the exact number.

## 3. `vj_verify_pmc_hc6` / `pre6` — 1.281 ms (32.0 µs/call) → projected ≤ 0.65 ms

Root causes in the current Astra object:
* `staged[5][256]` = 20,480 B static LDS pushed the object over the 12,288 B gate and capped
  residency at 3 WGs/CU.
* The 78 launched WGs (13×6) on 60 CUs leave 18 CUs double-loaded while 42 CUs run one WG.
* The paired-row dot loop had `if (!r) q[...] = fma(...)` inside the loop; the compiler
  if-converted it into executed FMAs + `v_cndmask` in **every** dot WG, adding ~50% wasted
  ALU. Each dot WG still read 3 F4 vectors (x, w0, w1) per iteration: 17.7 MB of L2
  requests per call for only ~2.4 MB unique data.
* The x² reduction lived in row-0's dot WG, forcing the q chain into the shared dot loop.

New `run<Pre>` (PMC path only; legacy non-PMC branch unchanged):

* **Role mapping by linear block index** keeps the host's 13×M launch unchanged. For M=6:
  36 row-pair dot WGs (R=2 rows × T=2 tokens), 3 x² WGs (one per token pair), 6 collapse
  WGs = **45 active WGs**, all on distinct CUs; the other 33 blocks return immediately.
* **R=2,T=2 dot WG:** each thread loads x for both tokens and both row weights once per
  1024-element step, reusing each vector across the other dimension and keeping four
  independent F4 chains (8 VGPR accumulators). Per-CU iteration loads drop from 6 F4
  (two old WGs) to 4 F4; total L2 request volume drops 17.7 MB → ~11.5 MB. Every per-row
  FMA chain still runs `i = tid*4; i < H; i += 1024` in ascending order, and the same
  half-wave xor + `ordered8` reduction gives bit-identical dot results.
* **Dedicated x² WG** per token pair computes the exact same `fmaf(x,x,q)` chain and is the
  13th arrival group; sinkhorn runs exactly once per token on the last arrival among 12
  dot WGs + 1 x² WG.
* **Collapse WG** recomputes the collapsed row after the RMS reduction instead of staging
  20 KiB in LDS (the collapse expression is pure and deterministic, so bits are identical).
  Static LDS is now **136 B**; VGPR 37, 0 spills, per-symbol text ~7.2 KiB.
* Shared sinkhorn call site is a single nounroll loop over the two won tokens, avoiding
  four inlined copies.

CPU checks verify the linear role partition covers every `(token,row)` exactly once for
M=2..12, every token gets 12 dot increments + 1 x² increment, and the R2/T2 dot and x²
accumulation chains are bit-identical to independent references. Live HC output parity
still needs the coordinator's GPU check.

## 4. `vj_ds41_micro_rms` — 0.694 ms (15.8 µs/call)

The old grid was only `count × M = 1 or 2 × 6 = 6 or 12 WGs` on a 60-CU GPU (over 90% of
CUs idle), and each WG's 8 half-waves serialized ~20 quantization blocks per half-wave.

* Host `pack_micro_rows` path now launches **8 WGs per token** for `vj_ds41_micro_rms`
  (`d.grid_x = 8*256`, `grid_y = M`; `vj_ds41_micro_aux` stays 1 WG/token).
* The kernel maps those 8 WGs: single row → 8 groups; pair → 4 groups per row
  (`row = bx & 1`, `group = bx >> 1`). Each WG still computes the full exact RMS sum (the
  reference 64-lane stride-64 FMA chain is unchanged) and quantizes a disjoint block stripe
  `b = hw + 8*group; b < nb; b += 8*groups`, so every output block has exactly one writer.
  For cols=5120 a single-row WG runs ~3 block iterations instead of 20; a pair WG runs 5
  instead of 20. If launched with the old grid (`gridDim.x != 8`) the kernel falls back to
  the original `group=0, groups=1` mapping, preserving direct-launch parity.
* VGPR 23, LDS 0, text 2032 B; aux is unchanged. Existing micro parity and the 40-layer
  mock schedule test (with the patched host object) pass.

**Offline projection:** quant phase units cut ~4–6× on 48 active WGs; the remaining fixed
launch/reduction cost projects the 44-call total into the ~0.35–0.45 ms range.

## 5. CPU parity and verification evidence

All logs are in this directory:

* `cpu_parity.log` — new 32-lane half-wave cached/uncached Top-6 matches the 64-lane DPP
  network bit-exactly for E=6,64,65,136,192 (including ties/duplicate logit rows) and
  weights; E=384 fallback path valid; PMC role mapping covers every token/row once and
  paired dot/x² chains are bit-identical; micro group stripes are a disjoint/complete
  partition of blocks (`single=8`, `pair=4+4`) and CPU emu agrees.
* `router_onepass_cpu.log` — repo `test_ds41_verify_router_onepass_cpu` PASS (all M=4/6,
  rows 136/384, ties, self-resetting counter).
* `macro_fuse_cpu.log` — repo `test_ds41_verify_macro_fuse_cpu` PASS for M=2..12.
* `rms_quant_cpu.log` — repo `test_ds41_rms_quant_cpu` PASS (modes 0/1/2, pair, no-out).
* `micro_batch_test.log` — repo `test_ds41_verify_micro_batch` PASS linked with the patched
  `core/ds41_dispatch_hot.cpp` object (CPU parity + 40-layer launch-count capture).
* `gate_full.log` — strict gate BEFORE/AFTER table for all three objects.
* `privacy.log` — repository privacy audit PASS; `git apply --check` of the patch PASS.

Deliverables:
* `hsaco/vj_ds41_verify_macro_router.hsaco`
* `hsaco/vj_ds41_verify_pmc_hc6.hsaco`
* `hsaco/vj_ds41_verify_micro_batch.hsaco`
* `SHA256SUMS` (3 columns: sha256, bytes, filename)
* `verify_router_hc_sub0p6ms.patch` (touches router/onepass/gu_compact/macro_router,
  HC collapse, rms_quant/micro_batch, `core/ds41_dispatch_hot.cpp`, and the one
  `tests/test_ds41_fast_verify.cpp` grid expectation for the wider micro grid).
