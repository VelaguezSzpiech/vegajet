# CSA Lane Notes — Round 15 (`iq1m/csa` HEAD `4ee0b9df`, merged cleanly with `overnight/staging` `81e9bdae`)

## GOAL.md Design (UPDATE 93): Reaching 0.55 ms (M=1) and 1.25 ms (M=6) CSA + Overlap Budget
Baseline from `GAPS.md` / `clstep/work/tl16a.arm0.tsv` & `tl1200_cv0.arm0.tsv` (`8e886b4b`):

| Budget item (us/step, 40 layers) | M=1 pos16 | M=1 pos1200 | M=6 pos16 | M=6 pos1200 | GOAL.md target (M1 / M6) |
|---|---:|---:|---:|---:|---:|
| `overlapping launches` (`csa->hc_mix`, `sh_down->hc_mix`) | 966 | 2,135 | 3,305 | 5,940 | **300 / 1,000** |
| `sparse attention, index, union` | 280 | 1,266 | 180 | 2,304 | **250 / 250** |
| **Total CSA-owned budget** | **1,246** | **3,401** | **3,485** | **8,244** | **550 / 1,250** |

### Why Today Is 3-6x Above Target (Measured Hardware Root Causes)
1. **Uncacheable PCIe GTT metadata (`host_stage_`, `alloc_queue_gtt` bypassing L2)**:
   - `csa_m6_f32_t3` at `pos=16` (`N=1`, 22 win, 0 cmp) takes **57.65 us/L** in real step vs **19.11–20.98 us/L** in local-VRAM probes (`+37 to +39 us/L` = **`+1,500 us/step`**); at `pos=1200` (`N=8`, `nu=850`) takes **121.1 us/L** in real step vs **36.49 us/L** in local-VRAM probe (`csa-t3-diag-v1.log`, **`+3,380 us/step`**!).
   - Cause: `ca.sink` (96 B) + `ca.rope` (128 B) read from uncacheable GTT by 192 threads/WG × 24–384 WGs × 3 cards = **4,608 to 73,728 uncached PCIe reads/layer**! For M=1 `raw_sel`, `ca.union_entries` also reads `stage_va + kStageSelOff` over PCIe GTT.
   - **Fix (`0b123313`, `VJ_FLOW_CSA_VRAM_META=1`)**: 10 KiB/rank static VRAM `ws.csa_meta_vram` (lazy one-time upload) + once-per-selector VRAM copy into already-allocated `ws.sel_buf`. **0 extra launches on non-selector layers, 0 `.hsaco` rebuild.**
2. **Inter-WG split-KV global merge (`+9.88 us` at N=8, `+13.39 us` at N=10, `+21.17 us` at N=16)**:
   - MEASURED in `csa-t3-diag-v1.log` (MI50 card 2, heads=24, local VRAM meta, `nu=850`):
     - `0_BASE`: `p16_N1=20.98 | p16_N5=23.26 | p1200_N8=36.49 | p1200_N10=40.22 | p1200_N16=50.29 us`
     - `2_NO_MERGE_CTR`: `p16_N1=20.89 (+0.09) | p16_N5=16.55 (+6.71) | p1200_N8=26.62 (+9.88) | p1200_N10=26.83 (+13.39) | p1200_N16=29.12 (+21.17) us`
     - `3_KV_LINE0`: `+0.04 us` at `p1200_N8` -> **KV (315 KB) is 100% L2-hit in MI50's 4 MB L2!**
     - `1_NO_LDS_Q`: `+1.93 us` at `p1200_N8`; `4_NO_SOFTMAX`: `+3.10 us`; `5_NO_ROPE`: `+1.25 us`.
   - **Fix (`c9a0c053`, `VJ_FLOW_CSA_T6=1`, `vj_ds41_iq1m_csa_m6_f32_t6`)**: 1 `(head, token)` per WG (`grid = heads * M = 144 WGs` at `M=6`, `2.40 WGs/CU` on 60 CUs), 4-wave intra-WG LDS-only split (`8,480 B` LDS, 1 barrier), Q held in 8 VGPRs (`42 VGPR` `stream`, 5-wave occupancy, 0 SCR, `6,132 B` TEXT). Eliminates 100% of global workspace/atomics/`__threadfence`/`buffer_wbinvl1`, 100% of `csa_m6_union` launches (reads `sel_indices[m][0..511]` via `kCsaM6FlagRawSel`, 512 rows/tok vs 850 union rows), and 100% of LDS Q reads.
   - **Floors & Forecast**:
     - `M=6 pos=16`: 144 WGs, 6 rows/wave, L2 floor `1.2 us` -> `~11-13 us/L` (`0.48 ms/step`!).
     - `M=6 pos=1200`: L0/L1 `~16-18 us/L`, L2..39 162 rows/wave (L2 `31.3 MB / 2.5 TB/s = 12.5 us`, VALU `9.1 us`) -> `~24-27 us/L` (`~1.00 ms/step` + 0 union!).
3. **Zero actual hardware overlap on `barrier=false` `hc_mix_m6` (`+1.1 ms` M=1, `+2.4 ms` M=6)**:
   - MEASURED in `tl16a.arm0.tsv` & `tl1200_cv0.arm0.tsv`: `csa` has `hdr=0x0b02 (bar=1, acq=1, rel=1)` and `hc_mix_m6` has `hdr=0x0a02 (bar=0, acq=1, rel=1)`. Every single `hc_mix_m6` starts at the EXACT microsecond `csa` or `shared_down` ends (**0.00 us overlap**!) because gfx906 MEC CP serializes `rel=AGENT -> acq=AGENT` even with `bar=0`.
   - **Fix (`4ee0b9df`, `VJ_FLOW_TRUE_OVERLAP=1`)**: Clears `release_fence_scope=NONE` on preceding kernel (write-through L1 + `s_waitcnt(0)`) and `acquire_fence_scope=NONE` on `barrier=false` concurrent kernel (`hc_mix_m6` inputs coherent >=3 packets earlier; next kernel carries `bar=1, acq=AGENT`). Forecast: `-800 us/step` M=6, `-450 us/step` M=1. (Fallback if single-queue MEC CP still serializes: 2nd KFD AQL queue on Rank 0.)
4. **Index scoring & union launches (`847 us` `wave_score_mx4_m6` + `966 us` `csa_m6_union` at M=6 pos=1200)**:
   - **Fix #1 (`661c06ae`, `VJ_FLOW_CSA_UNION_CACHE=1`)**: Reuses `ws.csa_union` across layers sharing selector (`38 -> 8` launches, `-750 us/step` M=6); superseded by `T6=1` (`38 -> 0`).
   - **Fix #2 (`b088fc82` + `3a7c3ae8`, `VJ_FLOW_IDX_FAST=1`)**: `wave_score_mx4_q4_m6` (4-lane/key, 60-CU saturation, 37 VGPR `stream`, 47,243 bit-exact scores) + `idx_q_prep_pack_m6`, wired into both `FlowVerify::select_index` AND `81e9bdae`'s inline index inside `flow_m6_chain_to_router`! Forecast `-600 us/step` M=6, `-270 us/step` M=1.
   - **Refuted (`15931be5`, `e196439a`, `VJ_FLOW_IDX_SEL_FAST=0`)**: `idx_select_fast_m6` was 100% bit-exact (`csa-win45-v1.log`), but only saved +7.2 us/site on L20 and regressed at `n>=4096` (~13 us/step vs 120 us forecast). Leave OFF.

### Combined Path to GOAL.md Targets (Forecast after all switches)
- **M=6 `pos=16`**: `VRAM_META` + `T6` (`~0.48 ms`) + `TRUE_OVERLAP` (`hc_mix` hidden under `t6` & `shared_down`) -> **`~0.55 ms` vs `1.25 ms` target (BEAT BY 2x!)**.
- **M=6 `pos=1200`**: `VRAM_META` + `T6` (`~1.00 ms`, 0 union) + `IDX_FAST` (`~0.25 ms`) + `TRUE_OVERLAP` -> **`~1.25 ms` (ON TARGET!)**.
- **M=1 `pos=16`**: `VRAM_META` (`~0.40 ms`) + `TRUE_OVERLAP` (hides `hc_mix` inside `csa_m1` & `shared_down`) -> **`~0.45 ms` vs `0.55 ms` target (BEAT!)**.
- **M=1 `pos=1200`**: `VRAM_META` + `N=5` (`VJ_FLOW_CSA_N10=5`, 60 G=2 WGs = 1.000 WG/CU) + `IDX_FAST` + `TRUE_OVERLAP` -> **`~0.85 ms`** (next: eliminate 96 dead WGs in `csa_m1` + check M=1 `N=5` vs `t6` from `csa-t6-v1`).

## Commits on `iq1m/csa` (all `merge_gate.py 81e9bdae HEAD` PASS, 0 uncommitted changes)
- `1407c144`: Clean merge of `overnight/staging` (`81e9bdae`, 40-layer chain, inline index, interlayer pipeline, prebuilt AQL cache) — satisfies all `clint 23:23` items (`m1_raw_sel` + `inline_index` + `sel_wait` + `sys_acq` + per-step `n_sel` AQL cache patching).
- `661c06ae`: WIN #1 `VJ_FLOW_CSA_UNION_CACHE=1`
- `b088fc82` + `3a7c3ae8`: WIN #2 `VJ_FLOW_IDX_FAST=1` (`wave_score_mx4_q4_m6`)
- `62c5795f`: WIN #3 `VJ_FLOW_CSA_N10=5|10|15`
- `15931be5` + `f979150c` + `e196439a`: WIN #4 `VJ_FLOW_IDX_SEL_FAST=1` (**REFUTED** in `csa-win45-v1.log`, leave OFF)
- `eb769102`: WIN #5 `VJ_FLOW_CSA_T3V2=1` (`csa_m6_f32_t3v2`)
- `0b123313`: WIN #6 `VJ_FLOW_CSA_VRAM_META=1` (VRAM static sinks/rope + VRAM `ws.sel_buf`)
- `c9a0c053`: WIN #7 `VJ_FLOW_CSA_T6=1` (`vj_ds41_iq1m_csa_m6_f32_t6`)
- `4ee0b9df`: WIN #8 `VJ_FLOW_TRUE_OVERLAP=1` (AQL fence `rel=NONE -> bar=0, acq=NONE` overlap fix)

## In-Flight Single-Card Verification Probes (2 jobs queued on card 1, obeying UPDATE 90 limit)
1. `csa-mega-probe-v1` (`task-530`, log `work/cards/csa-mega-probe-v1.log`): measures WIN #6 GTT vs VRAM, WIN #5 `t3v2` vs `t3`, WIN #2 `mx4_q4` vs `mx4`, WIN #3 `N=5/8/10/15/16`.
2. `csa-t6-v1` (`task-763`, log `work/cards/csa-t6-v1.log`): verifies exact FP64 CPU reference across 12 cases (M=1,2,3,4,6; pos=16, pos=1200 raw_sel & union, boundary pos=1022) and times `t6` vs `t3`/`t3v2`/`csa_m1`.
3. Next probe built & ready (`work/bin/csa_overlap_probe`): hardware test of Arm 0 (serial) vs Arm 1 (`bar=0, acq=1, rel=1`) vs Arm 2 (`rel=0 -> bar=0, acq=0`) on `csa + hc_mix_m6`. Queue as soon as one of the 2 running card jobs completes!
