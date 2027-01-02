# W84 Lane B — Fixed-cost macro family (standalone router + PMC fusion)

Deliverables in this work dir:
- `lane.patch` — applies cleanly (`git apply --check` verified on a fresh copy of `repo/`).
- `hsaco/vj_ds41_verify_macro_router.hsaco` — old `vj_verify_macro_router` + new `vj_verify_macro_router_v2` + `vj_verify_macro_hc_router6`.
- `hsaco/vj_ds41_verify_pmc_hc6.hsaco` — old `vj_verify_pmc_hc6`/`vj_verify_pmc_pre6` + new `vj_verify_pmc_hc6_v2`/`vj_verify_pmc_pre6_v2`.
- `logs/` — strict-gate, ISA-audit and CPU parity logs.

## What was implemented (all behind `VJ_DS41_VERIFY_MACRO_FUSED=1`, default OFF)

Boundary rule respected: `ar_post_v5` and Lane D files are untouched; `macro_router` is **not** folded into `ar_post_v5`.

1. **Standalone one-pass router v2** (`vj_verify_macro_router_v2`, in `vj_ds41_verify_macro_router.hip`).
   4-wave CTA, one `(expert row, token)` task per wave, 64-lane XOR reduction, same
   per-lane FMA chain (`dot4`) as the reference, cached-sigma half-wave Top-6, compact
   GU activation prep and schedule build. 7440 B `.text`, 36 VGPR, 1472 B LDS, 0 spills.
   Grid `router_v2_wgs(E,M) = ceil(E*M/4)`.
2. **True non-spinning fusion of the adjacent HC boundary + router launch**
   (`vj_verify_macro_hc_router6`, `HcRouter` 272 B ABI in `vj_ds41_verify_macro.hpp`).
   This replaces `[vj_verify_pmc_hc6][macro_router_v2]` with one kernel/launch per layer.
   - Grid = `(E+3)/4` router CTAs (4 expert-row waves each, all M tokens) + `25*ceil(M/3)`
     HC CTAs (24 row dot blocks + 1 x2 block per 3-token group).
   - HC dot/x2/sinkhorn use the exact reference accumulation/reduction order and the
     existing self-resetting `atomicInc` last-arrival rule (25 arrivals/token). No
     cross-workgroup spin/poll/ticket loop exists.
   - Each router CTA recomputes the collapse (inv via the exact 256-thread reference
     reduction, then staged FP32 `y` in LDS) so no cross-CTA dependency is needed; CTA 0
     writes the byte-identical FP32 `fr` (`hc.y`) image and then quantizes the GU Q8
     x/y images from it, replacing the old GU prep packet.
   - Rejected from fusion (falls back to old paths) unless M=2..6, 5120 columns,
     E<=192, `logits_stride >= 2*E`, HC flags == OutF32, `route.x == hc.y`, and the
     preceding packet is the PMC HC6 kernel.
   - Note on the literal `pmc_pre6` + `pmc_hc6` wording in the brief: `pmc_pre6`
     (attention pre, layer start) and `pmc_hc6` (attention->FFN boundary) are separated by
     the whole attention block and cannot be one launch without a grid barrier/spin.
     Lane B therefore fused the only truly adjacent, non-spinning pair in its files
     (`pmc_hc6` + router), which is also what removes 40 launches. Both PMC HC kernels
     were additionally accelerated (below).
3. **Optimized PMC HC v2 geometry** (`vj_verify_pmc_pre6_v2` and `vj_verify_pmc_hc6_v2` in
   `vj_ds41_verify_hc_collapse_v2.hip`): T=3 tokens/dot-WG, R=1 row/WG, 25 arrivals/token
   self-resetting counter, same per-accumulator FMA order and same collapse/emit4 math.
   Host grid: `25*ceil(M/3)+M` blocks. `pre6_v2` is selected for M<=6 when the flag is on;
   `hc6_v2` is selected for the boundary packet and is consumed by the fused launch (or
   stays as the faster fallback when fusion preconditions are not met).
4. **macro_chain left separate**: already 32 VGPR, 5568 B LDS, 13744 B `.text` (passes all
   gates) and its packet is not adjacent to the fused HC/router launch; unchanged.

Protected Raw M=1 (383-launch RawReplay) path is untouched; all edits are in the batched
verify path / macro router packet folding. No edits to `CMakeLists.txt` or
`ops/kernels/hsaco_gates.txt` are in `lane.patch`.

## Integrator-applied lines (required before building the modified objects)

Add to `ops/kernels/hsaco_gates.txt` (class `stream`):
```
vj_verify_macro_router_v2 stream
vj_verify_macro_hc_router6 stream
vj_verify_pmc_hc6_v2 stream
vj_verify_pmc_pre6_v2 stream
```
No new object targets or `cmake/hsaco_manifest.cmake` entries are needed (both existing
targets already compile these sources). `ops/kernels/vj_ds41_verify_macro.abi` and
`vj_ds41_verify_pmc.abi` already contain the new entries in `lane.patch`.

Optional new CPU test from the patch:
```
add_executable(test_ds41_verify_macro_fused_cpu tests/test_ds41_verify_macro_fused_cpu.cpp)
target_include_directories(test_ds41_verify_macro_fused_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(test_ds41_verify_macro_fused_cpu PRIVATE ${VJ_WARN} -ffp-contract=off)
add_test(NAME test_ds41_verify_macro_fused_cpu COMMAND test_ds41_verify_macro_fused_cpu)
```

## Hardware gate table (strict gate, gfx906, `--max-vgpr 40 --max-lds 12288`)

| kernel | VGPR | SGPR | LDS B | SCR/spill | .text B | flat | BFE64 | status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vj_verify_macro_router` (old fallback) | 40 | 72 | 8484 | 0 | 16240 | 0 | 0 | PASS |
| `vj_verify_macro_router_v2` (new) | 36 | 62 | 1472 | 0 | 7460 | 0 | 0 | PASS |
| `vj_verify_macro_hc_router6` (new fused) | 40 | 80 | 10368 | 0 | 12396 | 0 | 0 | PASS |
| `vj_verify_pmc_hc6` (old fallback) | 33 | 78 | 104 | 0 | 13872 | 0 | 0 | PASS |
| `vj_verify_pmc_pre6` (old fallback) | 33 | 78 | 104 | 0 | 13696 | 0 | 0 | PASS |
| `vj_verify_pmc_hc6_v2` (new) | 31 | 76 | 104 | 0 | 14012 | 0 | 0 | PASS |
| `vj_verify_pmc_pre6_v2` (new) | 31 | 76 | 104 | 0 | 13840 | 0 | 0 | PASS |

All gates satisfied: <=40 VGPR, <=12 KB LDS (max 10368), <=16 KB `.text` (max 16240),
0 private/scratch spills, 0 flat ops, 0 `s_bfe_i64`, 0 SYSTEM fences off BAR0, 0 spin/ticket
loops (only the reference self-resetting `atomicInc` arrival counters). Strict gate and ISA
audit logs: `logs/gate_macro_router.log`, `logs/gate_pmc_hc6.log`,
`logs/audit_macro_router.log`, `logs/audit_pmc_hc6.log` (drains OK, 0 hazards).

## CPU parity / fuzz logs

- `logs/cpu_tests.log`: existing `test_ds41_verify_macro_fuse_cpu` (M=2..12 dense/router/
  GU/chain/WoA/down exact with one-bit negative controls), `test_ds41_verify_macro_chain6_cpu`
  (M=1..6 exact, negative control rejected), `test_ds41_verify_pmc_kill_cpu` (PMC M2..12
  exact), `test_ds41_verify_router_onepass_cpu` (M=2,4,6 exact logits/ids, self-reset),
  `test_ds41_verify_collapse_cpu`, `test_ds41_verify_m12_packets_cpu --math` (M7..12 exact).
- `logs/test_fused_cpu.log` / `logs/test_fused_cpu_verify.log` (new test compiled from the
  applied patch): router_v2 dot order bit-exact vs CPU reference M=2..6 (M7..12 covered by
  the existing M12 CPU tests above), **half-wave Top-6 route ids identical to reference on
  10000 fuzz vectors (M=6, E=136, adversarial ties; weights bit-exact on first 100)**,
  synthetic 40-layer host fold gives 2→1 packets/layer = **-40 dispatches**, and ABI/grid
  validation of `fold_gu` / `fold_hc_router` with positive and negative cases.

## Dispatch delta

At M=6, 40 layers: promoted verify had `[ar_post_v5][pmc_hc6][macro_router][pmc_gu6]...`.
With `VJ_DS41_VERIFY_MACRO_FUSED=1`, `fold_hc_router` replaces the adjacent
`pmc_hc6 + router_v2` pair with one `vj_verify_macro_hc_router6` packet per layer;
`pre6_v2` keeps the same launch count. Net: **-1 dispatch/layer × 40 layers = -40
dispatches/step at M=6** (and M-independent for any M<=6).

## Predicted ms (offline model, no GPU claimed)

Baseline live 40L M=6 fixed block: macro_router 2.231 ms, pmc_hc6 1.073 ms,
pmc_pre6 1.230 ms (macro_chain 0.922 ms unchanged).

| item | baseline | modeled after | delta |
|---|---:|---:|---:|
| hc6 + router (40 launches — or 80 before fusion) | 3.304 ms | 1.10–1.35 ms (fused, ~28–34 us/layer) | -1.95 to -2.20 ms |
| pmc_pre6 (40 launches) | 1.230 ms | 0.60–0.80 ms (~15–20 us/layer, T=3 weight reuse) | -0.43 to -0.63 ms |
| macro_chain (unchanged, kept separate) | 0.922 ms | 0.922 ms | 0 |
| **total fixed macro family** | **5.456 ms** | **~2.6–3.1 ms** | **~-2.4 to -2.9 ms** |

Conservative expected step saving: **-2.0 to -2.5 ms at M=6**, M-independent (helps prose
most). Standalone `vj_verify_macro_router_v2` (when not fused) has 3× lower weight traffic
(1 weight read per row-token, no LDS sync barriers) and is modeled at ~15–22 us/call vs
55.8 us/call baseline.
