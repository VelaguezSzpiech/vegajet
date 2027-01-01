# DeepSeek-V4.1-Flash-1214 GIGA FITQ `t3/32` — Compaction-Ready Handoff (Wave 31 Complete -> Wave 32 In Flight)

**Updated:** 2026-12-20 13:28 CET  
**Repo:** `/srv/dev-bulk/vj-ds41-swarm/repo` | **Branch:** `feat/ds41-w31-turbo` (cleanly branched off `bcfb1a0`; golden tags `golden-ds41-recipe-e` and `golden-ds41-giga-fitq` remain untouched at `bcfb1a0`)  
**Binary & HSACOs:** `build-gpu/vegajet` fresh on `feat/ds41-w31-turbo`; `build-gpu/hsaco/` updated with **331 verified 3-column HSACOs** (28 Card-0 verified bit-exact Astra winners; backup at `build-gpu/hsaco.bak_bcfb1a0`).  
**Daily Driver:** `~/.local/bin/vegajet-ds41` updated with all live-verified W27–W31 Turbo flags (`--dry-run` PASS).

---

## 1. Live-Verified 3× MI50 Scoreboard (GIGA FITQ `t3/32`, `ctx=1M`, `M=12`, 100% Bit-Exact, 51–53 °C)

| Workload | W27 `run11` Baseline | **W31 Merged (`feat/ds41-w31-turbo`)** | Gain vs `run11` | Notes |
| --- | ---: | ---: | ---: | --- |
| **Repeat LONG128** | `246.91 tok/s` | **`289.77` clean / `290.63` MRI tok/s** | **`+42.9` (`+17.4%`)** | **NEW ALL-TIME RECORD** (beats Recipe E Q3 `286.36`!) |
| **Code64** | `118.86 tok/s` | **`128.63` cold / `133.56` warm tok/s** | **`+14.7` (`+12.4%`)** | 100% bit-exact (`sha=a10dc92b6b52`) |
| **Prose64** | `65.72 tok/s` | **`68.14` cold / `72.20` warm tok/s** | **`+6.5` (`+9.9%`)** | 100% bit-exact (`sha=57ac156f89cf`) |
| **Raw M=1 (Standalone)** | `25.02 tok/s` *(fell off SOL)* | **`66.14 tok/s` (`15.12 ms/tok`)** | **`2.64×` faster** | `w30_05` fused **40/40** ragged GIGA layers (`866 → 543` dispatches) |

### What Is Merged in `feat/ds41-w31-turbo` + `build-gpu/hsaco/`
- **28 Card-0 verified bit-exact Astra `.hsaco` winners** (from W28/W29/W30/W31):
  - `fitq_t3_gu_m` (`w29_07`: `8.74 → 6.03 ms` live @ M=12), `fitq_down_h128_m` (`w28_02`: `6.08 → 4.68 ms` live @ M=12), `fitq_verify_shared` (`w30_02`: `w4_gu` `3.74 → 2.26 ms` + fixed `w4_combine` 3.9 KB LDS), `router_onepass_m12` (`w31_02`: 112B ABI tiled + fused groups), `head_batch_m4/m6/m12` (`w29_06`: `1.69 → 1.34 ms`), `csa_splitkv_m` + `macro_reduce` (`w30_01`), `woa_v3` + `woa_v3_m12` + `woa_quant` (`w29_01` + `w30_04`), `dense_v5_m1/m2/m12` (`w30_04`), `moe_prep_pre6` (`w29_03`), `macro_attn` + `ultra_chain` (`w29_02`), `act_bridge` + `fitq_groups` (`w29_08`), `dspark_markov_conf` (`w29_04`), `sol_mega` + `raw_wob_mega` (`w30_05`), and all 5 Prose tree HSACOs (`w29_10`).
- **C++ systems stack:** `w29_10` (Prose Tree Rescue + Smart Exit V2 + Engram suffix-hint retention), `w30_05` (`VJ_DS41_RAGGED_SOL=1` + `VJ_DS41_FITQ_RAW_BRIDGE=1`), `w31_01` (`VJ_DS41_AQL_CONCURRENT_MOE=1`, `-160` AQL barriers/step verified `barrier0=160` live!), `w31_02` (`VJ_DS41_VERIFY_ROUTER_TILED=1` + `VJ_DS41_FUSE_ROUTER_GROUPS=1`).
- **Proven Dead Ends (DO NOT RE-TRY):** `VJ_DS41_PROSE_ADAPTIVE_TREE=1` (killed suffix-only, dropped Prose to `55.6` & Repeat to `149.5`), `VJ_DS41_VERIFY_TREE=1` Top2M6 (dropped Prose to `64.4` & Code to `103.4` on unaligned DSpark), `wob_ar_v7` (slower than `wob_ar_v6` on Card 0), `micro_rms` 20 KB LDS (regressed live), `w31_03` `fitq_prep_all` (flat on Card 0).

---

## 2. Active Wave 32 Work (In Flight / Immediate Next Steps)
1. **Signed FITQ AcceptMoE / CoPrune (`w32_01_astra_signed_fitq_acceptmoe_coprune`):** Astra Fast Mode agent running (`task-480`) to wire opt-in `VJ_DS41_FITQ_COPRUNE=1` (row 0 100% exact, protected boundary layers 0..2 & 37..39, 2×–3× fewer unique routed experts on draft rows m>=1 -> targeting 350+ Repeat / 200+ Code / 120–150+ Prose).
2. **Move 190 GiB Engram off SATA `$MNT/h` → NVMe `$MNT/ai-active`:** Remove legacy `v4.1-flash-1214-recipe-d` (`88 GiB`, freeing `277 GiB` on `$MNT/ai-active`), copy `model-00047/00048` (`190 GiB`) to `$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214/`, verify sha256, and point GIGA to NVMe Engram.
3. **Fast DSpark-to-GIGA KD Alignment (`s3_lanes_w26/w26_10_fast_dspark_kd_align/`):** Run `prepare -> features -> targets -> fit` to lift GIGA Prose acceptance from `0.90 → 2.5–3.5+` without changing GIGA target IQ.
4. **Final Live 3× MI50 Certification:** Merge `w32_01` (after Card-0 gate) + NVMe Engram + aligned DSpark and run full live 3× MI50 benchmark across Raw M=1, Prose64, Code64, and Repeat LONG128.
