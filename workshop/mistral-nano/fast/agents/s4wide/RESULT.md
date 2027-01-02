# Result — `swarm_strip8` Bounded Port (Track 4)

## Deliverables
- Adapted HIP kernel source: [swarm_strip8.hip](file:///srv/dev-bulk/builds/m5n/fast/agents/s4wide/swarm_strip8.hip)
- Launch contract & bit-identity proof: [PROOF_AND_LAUNCH.md](file:///srv/dev-bulk/builds/m5n/fast/agents/s4wide/PROOF_AND_LAUNCH.md)
- Original supplied reference (left unmodified for diffing): [wide.hip](file:///srv/dev-bulk/builds/m5n/fast/agents/s4wide/wide.hip)

## Summary of Changes vs `wide.hip` (`once_strip8`, `ONCE_M=10`)
1. Renamed kernel entry point to `swarm_strip8` with `constexpr unsigned M = 10u` (no `ONCE_M` macro dependency; no retuning).
2. Read dynamic token count `const unsigned m = a->m;` from unchanged `GemvSetFastKA` host ABI.
3. Gated GDP gate (`b < a->gate_wgs`) and BF16 router (`b - a->gate_wgs < a->router_wgs`) to execute only on `blockIdx.y == 0u`, covering all `a->m` tokens (`M = 10, 20, 30`) while preserving the `grid.x` contract (`gate_wgs = ceil(m/4) * (nh/2)`, `router_wgs = ceil(m/8) * 64`).
4. Updated router `r.x` / `r.y` group shifts to `size_t(first) * kMixDim` and `size_t(first) * r.rows` with `if (first >= m) return;` and `min(8u, m - first)` into unchanged `router8`.
5. Partitioned dense Q8 GEMV rows into `blockIdx.y` groups of ten (`m0 = blockIdx.y * 10u`, `grid.y = m / 10`), shifting `xq = g.xq + size_t(m0) * 3456u` (scalar SGPR base, preserving exact `3456u * r` immediate offsets inside `dot`) and `y = g.y + size_t(m0) * g.y_stride` (after `__syncthreads()`, with `m0 + r < m` epilogue guard), preserving the exact 8-split reduction and FMA order.

## Verification (Static / Offline Only — No Compilation Per Instructions)
- Checked [ceiling-dense.json](file:///srv/dev-bulk/builds/m5n/fast/swarm4/ceiling-dense.json): `verdict == "GO"`.
- Inspected only supplied `wide.hip` and ABI/kernel headers (`vj_m5n_gemv_m_body.hiph`, `vj_m5n_gdp_stage.hiph`, `vj_m5n_gemv_m_abi.hpp`, `vj_m5n_gdp_abi.hpp`, `vj_m5n_fmv.hiph`, `vj_m5n_glue_abi.hpp`).
- Verified `GemvSetFastKA`, `FastSeg`, `GdpKA`, and `FmvKA` layouts are untouched; `a->m` is already present in `GemvSetFastKA`.
- Verified `diff -u wide.hip swarm_strip8.hip` shows only the bounded port edits (zero changes to `router8`, `dot4`/FMA sequence, 8-split reduction tree, or `__launch_bounds__(512) __attribute__((amdgpu_num_vgpr(40)))`).
- Verified LDS requirement is `20480` bytes (`20 KiB <= 24 KiB`) and all added state is WG-uniform scalar (0 expected VGPR delta / 0 spills).
- Did not compile, run GPU/gpuq, or touch any files outside `/srv/dev-bulk/builds/m5n/fast/agents/s4wide`; coordinator runs build/ISA/accuracy gates.
