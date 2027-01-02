# Iron Rule Proof: `flow-csa-vram-meta-union` (`VJ_FLOW_CSA_VRAM_META=1`, `VJ_FLOW_CSA_UNION_CACHE=1`)

## 1. Problem (MEASURED)
- `clstep/work/tl16a.arm0.tsv` & `tl1200_cv0.arm0.tsv` (6 rows):
  1. `csa_m6_union`: **965.9 us** at `6@1200` (`38 launches × 25.42 us`). Only **8** layers (`L2, 8, 14, 20, 25, 30, 35, 39`) run an index selector; the other **30** layers share identical `cur_picks`, `cv`, and `n_sel` while `ws.csa_union` and `ws.csa_n_unique` remain untouched in VRAM.
  2. `csa_m6_t3`: **2,305 us (`57.62 us/L`)** at `6@16` and **4,843 us (`121.07 us/L`)** at `6@1200`, reading static `ca.sink` (96 B) and `ca.rope` (128 B) from uncacheable `host_stage_` GTT across all 3 cards simultaneously (`4,608..73,728` uncached PCIe reads/layer). Single-card `csa/work/cards/csa-mega-probe-v1.log` measured `+15.07 us/L` on Card 1 x8 (`34.75 -> 19.68 us` at `M6_p16_win`, `+26.92 us/L` at `M6_p1200 N=10`), while `csa-real-verify-v2.log` saw `+1.18 us/L` warm on a single card without 3-card PCIe contention.

## 2. Mechanism (Zero New Kernels, 100% Bit-Exact)
Ported from `iq1m/csa` (`661c06ae` + `0b123313`, now owned by `flow` per UPDATE 100/101):
1. `VJ_FLOW_CSA_UNION_CACHE=1` (default OFF, per-step re-read, included in AQL template key): sets `attn_c.union_reuse = true` on the 30 non-selector layers whose `(cv, n_sel)` match the cached selector layer, skipping `csa_m6_union` and `kStageSelOff` copies (`38 -> 8` launches).
2. `VJ_FLOW_CSA_VRAM_META=1` (default OFF, per-step re-read, included in AQL template key): adds `csa_meta_vram` (`40 × 256 B = 10 KiB/rank`) to `FlowM6RankWsLayout`, lazily uploaded once per rank per workspace owner via `flow_m6_upload_csa_meta`, with upload failure refusing the step, and points `ca.sink` / `ca.rope` to L2-cached VRAM instead of uncacheable `host_stage_` GTT.

## 3. Forecast (DERIVED)
- `csa_m6_union_cache`: `30 × 25.0 us = 750 us/step` at `6@1200` (exact launch elimination).
- `csa_vram_meta`: original 400 us forecast refuted at 6@16: flow_aux_p16 arm 2 MEASURED 125.2 us saved vs control. Use 125 us (3.125 us per layer) as proxy at 6@1200, not a long-context measurement.
- Total DERIVED joint budget: **875 us/step** (21.875 us/layer at 6@1200). Union reuse already exists in this branch. No double credit: metadata alone gets 125 us, tested only in combination.

## 4. Refutation Criteria
Refuted if alternating whole-step A/B at `pos=1200 M=6` fails `bitEq=1`, fails `VJ_IQ_EXACT=1`, still shows `>8` `csa_m6_union` launches with `VJ_FLOW_CSA_UNION_CACHE=1`, or saves `<450 us/step` combined at `6@1200`.
