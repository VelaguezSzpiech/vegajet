# Result: Structural `vj_m5n_block_score` (gfx906)

## Deliverables
- Source: `/srv/dev-bulk/builds/m5n/fast/agents/bkey/block.hip`
- Code object: `/srv/dev-bulk/builds/m5n/fast/agents/bkey/block.co`
- Disassembly: `/srv/dev-bulk/builds/m5n/fast/agents/bkey/block.isa`
- Gate log: `/srv/dev-bulk/builds/m5n/fast/agents/bkey/gate.log`

## Kernel Summary
- Symbol & ABI: `extern "C" __global__ __launch_bounds__(256) void vj_m5n_block_score(const IdxScoreLanesKA)` (kernarg size `216` bytes, matching `stock.hip`).
- Mapping: `256` threads/WG (`4` waves/WG, `kSplit = 4` lanes per key) mapped to `64` keys/WG, one query per `blockIdx.x` (`t = blockIdx.x`, `j = (blockIdx.y << 6) + (threadIdx.x >> 2)`, `sub = threadIdx.x & 3`).
- Arithmetic: `dot4` (`v_dot4_i32_i8`) on signed low/high nibbles scaled by 16 (`(v << 4) & 0xf0f0f0f0u`, `v & 0xf0f0f0f0u`) against `alternating`-permuted query bytes in LDS, reduced across the 4-lane quad via `__shfl_xor(..., 1, 64)` and `__shfl_xor(..., 2, 64)`, exact arithmetic shift `>> 4`, followed by `fmaf(fmaxf(float(dot[h] >> 4) * (lqs[h] * ks), 0.0f), lw[h], score)` (identical arithmetic to `stock.hip` / `short_runs.hip`).
- Remap and guards: preserves `rows.runs ? row_at(rows, t) : RowAt{rows.lane_rows + t, 0u}`, coarse (`a.pos == 0` -> `8 * j`) and fine (`a.pos != 0` -> `8 * blocks[__umul24(t, a.nmax >> 3) + (j >> 3)] + (j & 7)` with `blocks = (const uint32_t*)(a.score + size_t(rows.m) * 131072)`), `j < a.nmax` bounds guard, and causal guard (`key <= r.pos`, writing `-__int_as_float(0x7f800000)` when `j < a.nmax && key > r.pos`).

## Exact Launch & Scratch Requirements
- **Block dimensions (`blockDim`):** `(256, 1, 1)` (changed from `(64, 1, 1)` in `stock.hip`; 64 keys/WG unchanged).
- **Grid dimensions (`gridDim`):** `(M, (nmax + 63) / 64, 1)` (unchanged from `stock.hip`: `M` queries on `grid.x`, e.g. `4`, `8`, `12`; `ceil(nmax / 64)` 64-key tiles on `grid.y`, e.g. `2048` at `nmax = 131072` for coarse and fine).
- **Dynamic shared memory (`sharedMemBytes`):** `0` bytes (static LDS is `544` bytes for `QueryLDS`: `uint4 q[4][8]` + `float scale[4]` + `float weight[4]`).
- **Private / scratch memory:** `0` bytes per lane (no spills, no scratch).
- **Global scratch memory:** `0` extra bytes (reuses the stock `a.score` buffer and fine block-index tail at `a.score + size_t(rows.m) * 131072`).
- **Kernarg ABI:** `IdxScoreLanesKA` (`216` bytes), identical to `stock.hip`.

## Verification (`gate.log`)
Command run (with `P=/srv/dev/projects/m5n-fast B=/srv/dev-bulk/builds/m5n/fast VJ_ALLOW_GPU=0`):
`bash compile >gate.log 2>&1` (exit code `0`)

```text
2026-12-29T01:07:38Z	1737/1737	block-1m-neon build rc=0
2026-12-29T01:07:38Z	1737/1737	block-1m-extract build rc=0
=== STRICT GATE: block.co ===
kernel                                       VGPR SGPR    LDS  SCR   TEXT FLAT MUL32 BFE64  STATUS
vj_m5n_block_score                             20   20    544    0   1560    0     0     0  PASS(<=40 6-wave)
```

All gate constraints satisfied:
- `VGPR = 20` (`<= 40`)
- `SGPR = 20`
- `LDS = 544` bytes static, `0` bytes dynamic
- `SCR = 0` (no spills, no scratch)
- `TEXT = 1560` bytes (`<= 24576`)
- `FLAT = 0`, `MUL32 = 0`, `BFE64 = 0`
- Symbol/ABI check `vj_m5n_block_score=216`: `PASS`
