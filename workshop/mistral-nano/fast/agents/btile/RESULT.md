# Result: `btile` Dense Loop Redesign (`once_strip4`)

## Deliverables
- `/srv/dev-bulk/builds/m5n/fast/agents/btile/tile.hip`
- `/srv/dev-bulk/builds/m5n/fast/agents/btile/gate.log`
- `/srv/dev-bulk/builds/m5n/fast/agents/btile/RESULT.md`

## Design Summary (`tile.hip`)
- Kept the `S==4` GDP/router prefix, segment search, ABI (`once_strip4=640`), grid/launch bounds (`64 * S`, `amdgpu_num_vgpr(40)`), dynamic LDS layout (`8192B` M4/M8, `12288B` M12, zero activation LDS, zero static LDS), and exact oracle FMA/reduction tree unchanged from `stock.hip`.
- Redesigned the `K=3072`, `S=4`, `M=4/8/12` (`ONCE_M`) dense loop to decouple weight scale (`wd`), activation scale (`dx`), and activation (`xq`) latency without extra VMEM reads or spills:
  - **2-stage VMEM ping-pong across `u`** (`Phase A` / `Phase B` + peeled 2-step epilog, `chunk/2 - 1 = 11` steady iterations): issues `lo`, `hi`, then `wd` (last) for `u+1` at the top of step `u`, preserving exact single-read weight/scale access (`72` VMEM loads/wave) and zero out-of-range reads.
  - **Weight scale decoupling**: separates `dot4(lo)` / `dot4(hi)` from `half(wd)` via a `VJ_SCHED_BARRIER()` in group 0 so `wd` is not waited on before `lo`/`hi` dot products.
  - **2-row SMEM activation ping-pong (`grp = 0 .. M/2 - 1`)**: prefetches the next 2-row `xq` pair before computing the current 2-row pair, keeping at most 4 rows (32 SGPRs) live while hiding L1K/L2 activation latency across groups and across the `u -> u+1` boundary.
  - **Vectorized activation scales (`float2`)**: loads `dx` once per 2 `u`-steps alongside `xq` in Phase A, consumes `.x` after `dot4`, and retains `.y` in `dx_b[M]` for Phase B (zero `dx` SMEM loads in Phase B).

## Verification
Command run (single invocation, stopped on failure per instructions):
```bash
bash compile >gate.log 2>&1
```
- Exit status: **FAILED (`rc=1`)** at `tile m4` (`verified-build` recorded `1737/1737 tile m4 build rc=1`).
- Cause in `/srv/dev-bulk/builds/m5n/fast/agents/btile/gate.log`:
  - `tile.hip:61:31: error: static data member 'value' not allowed in local struct 'PrefetchOn'`
  - `tile.hip:64:31: error: static data member 'value' not allowed in local struct 'PrefetchOff'`
- Note for coordinator: `PrefetchOn` / `PrefetchOff` were declared as local structs inside `once_body` with `static constexpr bool value` (invalid in C++17 local classes; moving the two 1-line tag structs to file scope or using `static constexpr bool value()` fixes the syntax error). Per the stop-on-failure / no-second-design rule, no further edits or compiles were attempted.
- `vj_strict_gate.py` and `.text` size checks did not run because `tile m4` failed to compile.
