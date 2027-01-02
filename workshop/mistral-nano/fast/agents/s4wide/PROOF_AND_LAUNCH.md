# `swarm_strip8` Bounded Port — Launch Contract & Bit-Identity Proof

Source: [swarm_strip8.hip](file:///srv/dev-bulk/builds/m5n/fast/agents/s4wide/swarm_strip8.hip)
Base reference: [wide.hip](file:///srv/dev-bulk/builds/m5n/fast/agents/s4wide/wide.hip) (`once_strip8`, `ONCE_M=10`)
Ceiling gate evidence: [ceiling-dense.json](file:///srv/dev-bulk/builds/m5n/fast/swarm4/ceiling-dense.json) (`verdict: "GO"`)

## 1. Host ABI & Launch Geometry

- **Kernel symbol:** `extern "C" __global__ void swarm_strip8(const GemvSetFastKA)`
- **Host ABI:** `vegajet::m5n::GemvSetFastKA` ([vj_m5n_gemv_m_abi.hpp](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_gemv_m_abi.hpp)) is **unchanged**. Dynamic token count is read from `a->m`.
- **Supported target batch sizes:** `a->m` in `{10, 20, 30}` (exact multiples of 10).
- **Block dimensions:** `(512, 1, 1)` (8 waves of 64 lanes).
- **Dynamic LDS:** `20480` bytes (`10 * 512 * sizeof(float) = 20 KiB`, within the `24 KiB` budget; passing `24576` bytes is also valid).
  - Dense path uses `10 * 512 * 4 = 20,480 B`.
  - Router path uses `<= 8 * 64 * 16 = 8,192 B`.
  - Gate path uses `2 * 32 * 4 = 256 B` (actually `52 * 4 = 208 B`).
- **Grid dimensions:** `(grid_x, grid_y, 1)`:
  - `gate_wgs = ceil(m / 4) * (gdp.nh / 2)` (requires even `gdp.nh`, identical to `wide.hip`; `0` when GDP gate is absent):
    - `M = 10`: `3 * (nh / 2)`
    - `M = 20`: `5 * (nh / 2)`
    - `M = 30`: `8 * (nh / 2)`
  - `router_wgs = ceil(m / 8) * 64` (requires `router.rows <= 512`, identical to `wide.hip`; `0` when router is absent):
    - `M = 10`: `2 * 64 = 128`
    - `M = 20`: `3 * 64 = 192`
    - `M = 30`: `4 * 64 = 256`
  - Dense segments `seg[0..nseg-1]`: `seg[0].wg_end = gate_wgs + router_wgs + seg[0].rows / 64`, `seg[i].wg_end = seg[i-1].wg_end + seg[i].rows / 64` (`seg[i].rows % 64 == 0`, `seg[i].cols == 3072`, `seg[i].xd == nullptr`, packed strip8 `wq`/`wd`, inline xq+scales row stride `3456` bytes).
  - `grid_x = (nseg > 0) ? seg[nseg - 1].wg_end : (gate_wgs + router_wgs)`.
  - `grid_y = m / 10` (`1` for `M = 10`, `2` for `M = 20`, `3` for `M = 30`).
  - Note on ragged `m % 10 != 0`: the dense epilogue guards `m0 + r < m` and entry guards `m0 >= m`, so no out-of-bounds stores occur, but the inner `dot` loop unconditionally loads `xq + 3456u * r` for `r = 0..9` to preserve the exact immediate-offset addressing of `once_strip8`; therefore `m % 10 == 0` (or `g.xq` padded to `10 * grid_y` rows) is required.

## 2. Exact Cell Coverage & Bit-Identity Proof

### A. GDP Gate Logits (`blockIdx.x < a->gate_wgs`)
- `blockIdx.y != 0` returns immediately without reading or writing global memory.
- For `blockIdx.y == 0`: `side = VJ_UNIFORM(w >> 2) in {0, 1}`, `head = 2 * b + side` spans `[0, ceil(m / 4) * nh)`.
- Write `nh = 2k` (even) and `b = q * k + j` (`0 <= j < k`):
  - `side = 0`: `head = q * 2k + 2j` => `h = 2j`, `first = 4q`.
  - `side = 1`: `head = q * 2k + 2j + 1` => `h = 2j + 1`, `first = 4q`.
- Both halves always share identical `first = 4q` and identical upper bound `min(m, first + 4u)`, guaranteeing lockstep `__syncthreads()` inside `gate_logits_stage` and between loop iterations for all `M in {10, 20, 30}`:
  - `M = 10`: groups `[0..3], [4..7], [8..9]`.
  - `M = 20`: groups `[0..3], [4..7], [8..11], [12..15], [16..19]`.
  - `M = 30`: groups `[0..3], [4..7], [8..11], [12..15], [16..19], [20..23], [24..27], [28..29]`.
- Every `(t, h)` in `[0, m) x [0, nh)` is computed once via unchanged `vjm5ngdp::gate_logits_stage` with identical input `gate.x + uint64_t(t) * gate.x_stride` and output `gate.rec[(t * gate.nh + h) * 4u + tv]`. Every cell is bit-identical to `once_strip8` / `gate_rows_wg`.

### B. BF16 Router (`a->gate_wgs <= blockIdx.x < a->gate_wgs + a->router_wgs`)
- `blockIdx.y != 0` returns immediately without reading or writing global memory.
- For `blockIdx.y == 0`: `b = blockIdx.x - a->gate_wgs` spans `[0, ceil(m / 8) * 64)`.
- `group = b >> 6` spans `[0, ceil(m / 8))`, `first = group * 8u < m`, `chunk = min(8u, m - first)`:
  - `M = 10`: `(first=0, chunk=8)`, `(first=8, chunk=2)`.
  - `M = 20`: `(first=0, chunk=8)`, `(first=8, chunk=8)`, `(first=16, chunk=4)`.
  - `M = 30`: `(first=0, chunk=8)`, `(first=8, chunk=8)`, `(first=16, chunk=8)`, `(first=24, chunk=6)`.
- For each group, `wg = b & 63u` spans `[0, 63]`, covering `row = wg * 8 + wave` over `[0, 511]`, guarded by `row < r.rows`.
- Pointer shifts `r.x += size_t(first) * kMixDim` and `r.y += size_t(first) * r.rows` align with `FmvKA` row strides (`kMixDim = 3072` for `x`, `r.rows` for `y`; identical to `first * 512u` when `r.rows == 512`, and safe if `r.rows < 512`).
- `router8` is completely unchanged from `wide.hip`. Every cell `y[t * r.rows + row]` for `t in [0, m)`, `row in [0, r.rows)` is computed with the exact same FMA order and `vjred::sum<8>` reduction, hence bit-identical.

### C. Dense Q8 GEMV (`blockIdx.x >= a->gate_wgs + a->router_wgs`)
- Segment selection (`i`, `base`, `g`) and column tile `n = (blockIdx.x - base) * 64u` are unchanged from `wide.hip`.
- `blockIdx.y in [0, m / 10)` selects row group `m0 = blockIdx.y * 10u`:
  - `M = 10`: `y=0 -> [0..9]`.
  - `M = 20`: `y=0 -> [0..9]`, `y=1 -> [10..19]`.
  - `M = 30`: `y=0 -> [0..9]`, `y=1 -> [10..19]`, `y=2 -> [20..29]`.
- `xq = g.xq + size_t(m0) * 3456u` shifts the activation base by `m0` inline-Q8 rows (`3072` int8 + `96 * 4` fp32 scales = `3456` bytes/row).
- `y = g.y + size_t(m0) * g.y_stride` shifts the output base by `m0` rows after `__syncthreads()`.
- The K-loop (`u = w * 12 .. (w + 1) * 12 - 1`), `dot4` chain (`a.x..a.w, b.x..b.w`), `fmaf(float(v), dw * dx, acc[r])`, LDS staging `L[r * 512 + tid] = acc[r]`, and 8-split reduction tree `((p[0]+p[256]) + (p[128]+p[384])) + ((p[64]+p[320]) + (p[192]+p[448]))` are **instruction-for-instruction identical** to `once_strip8` (`ONCE_M=10`).
- Every output cell `g.y[(m0 + r) * g.y_stride + n + lane]` for `t = m0 + r in [0, m)`, `col = n + lane in [0, g.rows)` is bit-identical to `once_strip8`.

## 3. Static Resource Budget (`<= 40 VGPR, 0 spills, <= 24 KiB LDS`)

- `__launch_bounds__(512) __attribute__((amdgpu_num_vgpr(40)))` is preserved verbatim.
- All additions relative to `once_strip8 (ONCE_M=10)` are strictly workgroup-uniform scalar (SGPR) values and branches:
  - `m = a->m` (kernarg SGPR load),
  - `blockIdx.y != 0u` scalar early exits for gate/router,
  - `min(m, first + 4u)` and `min(8u, m - first)` scalar bounds,
  - `m0 = blockIdx.y * 10u`, `xq = g.xq + size_t(m0) * 3456u` (replaces `g.xq` in the K-loop with the same 64-bit SGPR pointer and keeps compile-time `3456u * r` immediate offsets),
  - `y = g.y + size_t(m0) * g.y_stride` computed after `__syncthreads()` (not live across the K-loop).
- **Expected VGPR delta vs `once_strip8 (ONCE_M=10)`:** 0 VGPRs, 0 spills.
- **LDS:** `20480` bytes (20 KiB) dynamic, `0` bytes static (`<= 24 KiB`).
- Coordinator runs the compile/ISA/spills/accuracy gates.
