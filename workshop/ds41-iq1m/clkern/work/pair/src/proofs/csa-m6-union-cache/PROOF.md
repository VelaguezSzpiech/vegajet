# Proof: csa-m6-union-cache (Site-level `csa_m6_union` reuse across layers sharing an index selector)

## Measured Critical-Path Block
From `clstep/work/tl1200_cv0.arm0.tsv` (`gate/math_engine/catalogs/critpath/pos1200_m6.txt`, MEASURED):
- `r0 csa_m6_union`: **38 launches/step = 965.9 us/step (25.42 us/launch)** on the critical path at `pos=1200, M=6`.
- `r1/r2 csa_m6_union`: 38 launches/step (~25.1 us/launch).

## Structural Redundancy
In DeepSeek-V4.1-Flash-1214:
- Layers 0..1 have `compress_ratio == 0` (no compressed KV, no union).
- Layers 2..19 have `compress_ratio == 2`, `cv[i] = (pos + i + 1) / 2`, with 3 selector sites: L2 (serves L2..7), L8 (serves L8..13), L14 (serves L14..19).
- Layers 20..39 have `compress_ratio == 1`, `cv[i] = pos + i + 1`, with 5 selector sites: L20 (serves L20..24), L25 (serves L25..29), L30 (serves L30..34), L35 (serves L35..38), L39 (serves L39).

`vj_ds41_iq1m_csa_m6_union` is a pure deterministic function of `(sel_indices[0..m-1][0..511], cv[0..m-1], n_sel[0..m-1], m, max_unique)` writing `(ws.csa_union, ws.csa_n_unique)` in each rank's dedicated VRAM `FlowM6RankWsLayout`. No other kernel reads or writes `ws.csa_union` or `ws.csa_n_unique` (verified across `core/`).

Therefore, on the **30 non-selector layers** at `pos=1200` (L3..7, L9..13, L15..19, L21..24, L26..29, L31..34, L36..38), re-running `vj_ds41_iq1m_csa_m6_union` writes the exact same bytes already resident in `ws.csa_union` and `ws.csa_n_unique`.

## Design & Safety Invariants
1. Add `bool union_reuse = false` to `FlowM6AttnChain`.
2. In `FlowM6Dispatch::enqueue_rank_attention`: when `need_union && !m1_raw_sel && c.union_reuse`, skip launching `vj_ds41_iq1m_csa_m6_union` while still passing `ca.union_entries = ws.csa_union` and `ca.n_unique_ptr = ws.csa_n_unique`.
3. Include `!chain.union_reuse` in `rank_attn_template_key` (`need_union && !chain.union_reuse`) so prebaked AQL templates never collide between fresh-union and reused-union layers.
4. Skip the 12 KiB `memcpy(hp + kStageSelOff, ...)` in `flow_m6_attention` / `flow_m6_chain_to_router` / `flow_m6_chain_after_site` only when `union_reuse && !(m == 1 && flow6_csa_m1_ && flow6_csa_m1_rawsel_)` so `m1_raw_sel` (which reads `kStageSelOff` directly, and where `capture_dspark_tap` on L37..39 can overwrite `host_stage_` at `m >= 5`) is never disturbed.
5. Runtime switch `VJ_FLOW_CSA_UNION_CACHE` (default OFF), read per step inside `prefill_engine.hpp` (compatible with `VJ_IQ_SWEEP_OPTS` step-to-step toggling). Cache state (`union_valid`, `union_cv[6]`, `union_nsel[6]`) starts `false` every step, resets on every selector layer (`h.has_idx_q`), and only enables `union_reuse = true` when `union_valid && cv == union_cv && n_sel == union_nsel` (for `cv_max > 512`).

## Forecast & Refutation
- **Forecast (DERIVED)**: 30 eliminated `csa_m6_union` launches × 25.0 us = **-750.0 us/step (-0.75 ms/step)** at M=6 pos=1200 (0 us change at pos=16; 0 us change at M=1 when `rawsel=1`).
- **Exactness**: Bit-for-bit identical output (`relL2 = 0.0` vs switch off), zero dependency on residency, cache state, or timing.
- **Refuted if**: Any CPU test or `VJ_IQ_EXACT=1` fails, launch trace shows >8 `csa_m6_union` launches at pos=1200 M=6 with switch on, or 41-rep alternating whole-step A/B at pos=1200 M=6 saves < 450 us/step.
