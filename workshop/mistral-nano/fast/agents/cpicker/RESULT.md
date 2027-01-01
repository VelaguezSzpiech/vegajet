# Turbo-Max Fused Planner (`tail.hip`) — Result

## Deliverables
- `/srv/dev-bulk/builds/m5n/fast/agents/cpicker/tail.hip` — HIP source copied from `route.hip` and extended with fused Turbo-Max tail pruning, `M = 1..16` grouped planning (`block = max(8, M) * 64`), ABI72 `DirectRoute::prune_mask`, and isolated scalar/wave pruning helpers.
- `/srv/dev-bulk/builds/m5n/fast/agents/cpicker/tail.hsaco` — Compiled gfx906 code object produced by `bash compile` (attempt 1/3, exit code 0).

## Ceiling Context (`ceiling.json`)
- Roofline gate verdict: `GO` (`measured_total_ms = 1.9971`, `floor_total_ms = 1.4035`, `efficiency_pct = 70.28`, `ceiling_gain_ms = 0.5936` >= `min_gain_ms = 0.500`, `knee_ms = 0.35`, 28 layers, 42,105,600 bytes/layer @ 840.0 GB/s).
- No runtime performance claim is made here (offline CPU-only build and gate verification only).

## ABI (`DirectRoute`, 72 bytes)
`DirectRoute` reuses the existing 4-byte trailing padding after `rows` without changing struct size or alignment:

| Field | Type | Offset | Size | Encoding / Notes |
|---|---|---:|---:|---|
| `router` | `m5n::RouterArgs` | `0` | `64` | Unchanged (`logits`, `bias`, `ids`, `w`, `scale`, `items`, `tokref`, `nitems`) |
| `rows` | `uint32_t` | `64` | `4` | Active row count `M` (`1..16`) |
| `prune_mask` | `uint32_t` | `68` | `4` | Bits `0..15`: per-row enable mask (`(prune_mask >> row) & 1u`); bits `16..31`: runtime `permille` (`prune_mask >> 16`). `0` preserves unpruned behavior. |

Compile-time assertions in `tail.hip`:
- `static_assert(sizeof(DirectRoute) == 72);`
- `static_assert(offsetof(DirectRoute, rows) == 64 && offsetof(DirectRoute, prune_mask) == 68);`
- `static_assert(sizeof(Item) == 32 && sizeof(RouterArgs) == 64);`
- `static_assert(M5N_GROUP == 4 && M5N_ROUTE_WAVES >= 8 && M5N_ROUTE_WAVES <= 16);`

## Planner & Pruning Semantics
- **Workgroup & range**: `M = 1..16`, single workgroup of `max(8, M) * 64` threads (`M5N_ROUTE_WAVES` in `8..16`, 512..1024 threads).
- **16-row packed LDS scan (`info[528]`, 2112 B dynamic LDS)**:
  - Bits `0..15`: 16-bit per-expert kept row mask (`meta & 0xFFFFu`).
  - Bits `16..23`: exclusive group prefix / wave group total (max `160 <= 255`).
  - Bits `24..31`: exclusive token prefix / wave token total (max `160 <= 255`).
- **Top-10 IDs & weights**:
  - Exact top-10 expert IDs are always written to `ids[row*10 + l]` in original top-10 order.
  - When `(prune_mask >> row) & 1u` is set, smallest normalized weights (`my_sig / sum * scale`) are pruned to match `fast_mass::tail` (`oracle.hpp`): FP64 total/kept accumulation, exact ties drop later lanes (`63 - __builtin_clzll(hit)`), minimum 6 kept (`kMinKeep = 6`), drop condition `(total - kept + dw) * 1000.0 <= total * double(permille)`.
  - Dropped lanes write `w[off] = 0.0f` and `tokref[off] = 0u`, and are excluded from `atomicOr`, group `items`, and `*nitems`.
  - Kept lanes renormalize `w[off] = float(double(mw) * (total / kept))` when any lane is dropped, and preserve exact expert order (`0..511`) and ascending row order (`0..15`) inside groups.
- **Isolated helpers for coordinator scalar/wave reuse (`namespace m5n`)**:
  - `__host__ __device__ __forceinline__ uint32_t m5n::prune_tail_scalar(float* w, uint32_t permille)` — array-free scalar helper matching `fast_mass::tail`, zeroing dropped entries, renormalizing kept entries in-place, returning the 10-bit keep mask.
  - `__device__ __forceinline__ uint32_t m5n::prune_tail_wave(float& mw, uint32_t l, uint32_t permille)` — 64-lane wave helper operating on lanes `0..9` in-place and returning the wave-uniform 10-bit keep mask.

## Verification (`VJ_ALLOW_GPU=0 bash compile`, attempt 1/3)
- Protected-file integrity check via wrapper: `1737/1737` `PROTECTED.sha256` passed (`rc=0`).
- Strict gate (`tail.hsaco`):

| Kernel | VGPR | SGPR | LDS | SCR | TEXT | FLAT | MUL32 | BFE64 | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `vj_m5n_direct_route` | 38 | 36 | 0 | 0 | 4824 | 0 | 0 | 0 | `PASS(<=40 6-wave)` |

- Constraints checked:
  - `VGPR = 38 <= 40`: PASS
  - `SCR = 0` (no spill): PASS
  - `MUL32 = 0` (no MUL32): PASS
  - `TEXT = 4824 <= 24576`: PASS
  - `HAZ = 0`: PASS
