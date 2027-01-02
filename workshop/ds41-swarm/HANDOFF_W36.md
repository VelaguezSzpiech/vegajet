# VegaJet DS4.1 GIGA FITQ `t3/32` — Wave 36 Handoff (2026-12-20 16:05 CET)

## 1. Live System & Repo State
- **Repo:** `/srv/dev-bulk/vj-ds41-swarm/repo` — **clean working tree at `HEAD 4a2f221`** (golden tags `golden-ds41-recipe-e` and `golden-ds41-giga-fitq` remain untouched at `bcfb1a0`).
- **HSACO Bundle:** `build-gpu/hsaco/SHA256SUMS` — **348** 3-column (`sha256  size  name`) entries.
- **Hardware:** 3× MI50 (`<pci-0c>`, `<pci-45>`, `<pci-48>`), `gpuq status` idle (`mode=managed`, `queue_clear_cards=[0,1,2]`), `Swap == 0 B`.
- **NVMe Engram (Done & Byte-Verified):** Both 95 GiB shards (`model-00047/00048`, `190 GiB` total) copied to `$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214/` (`$MNT/h` kept untouched as backup). Fail-closed `VJ_DS41_ENGRAM_DIR` override wired in `core/vm_ds41_engram_host.cpp` and baked into `~/.local/bin/vegajet-ds41` (scale preload dropped to `4.0s`).

## 2. Live-Verified Scoreboard (GIGA FITQ `t3/32`, 3× MI50, `ctx=1,048,576`, 0 Fallbacks, 51–53 °C)
| Workload | W27 Baseline | W31 Live | **W33 Live (Lossless NVMe + `FUSE_W4_ACT`)** | **W33 Opt-In Turbo (`COPRUNE=1`)** |
|---|---:|---:|---:|---:|
| **Prose64** (cold / warm) | 65.72 | 68.14 / 72.20 | **70.90 / 73.70 tok/s** (`sha=57ac156f89cf`) | 62.91 / 63.94 *(keep OFF for Prose)* |
| **Code64** (cold / warm) | 118.86 | 128.63 / 133.56 | **131.70 / 133.75 tok/s** (`sha=a10dc92b6b52`) | **145.89 / 149.34 tok/s** (+25.6% vs W27) |
| **Repeat128** (cold / warm) | 246.91 | 289.77 / 290.63 | **291.08 / 291.32 tok/s** (`sha=5aea9ba528f7`) | 288.26 / 290.44 *(W35-01 now restores 114/120 barriers)* |
| **Raw M=1** (`--spec off`) | 25.02 | **66.14 tok/s** | 61.72 *(caught `RAW_FUSE_BRIDGE=1` regression; now pinned `=0`, use `RAW_FUSE_STAGE0=1`)* | — |

## 3. Merged & Card-0 Verified Wins Ready to Benchmark at `4a2f221`
- **`w32_01` Signed FITQ CoPrune (`VJ_DS41_FITQ_COPRUNE=1`):** Opt-in turbo (`1.34×–1.85×` Card-0 MoE, row 0 exact).
- **`w32_03` + `w32_05` + `w35_03` Raw M=1 Trio:** `VJ_DS41_RAW_CONCURRENT_MOE=1` (`barrier0=40`), `VJ_DS41_FITQ_COMBINE_PAIR=1` (`1.09×` Card-0), `VJ_DS41_FITQ_RAW_FUSE_STAGE0=1` (`108.0 → 104.3 µs/layer`, `-40` launches, bit-exact; requires `RAW_FUSE_BRIDGE=0`, `RAW_FUSE_IN=0`).
- **`w33_02` Delete `w4_act` (`VJ_DS41_FITQ_FUSE_W4_ACT=1`):** `-40` launches/step, `1.27×` Card-0 at M=6, bit-exact.
- **`w33_03` Runtime Draft Overlay (`VEGAJET_DSPARK_DRAFT_OVERLAY`):** Loads 23 verbatim MTP tensors (`98.5 MB` `draft.safetensors`) in-memory with zero 93 GiB pack copy and zero target weight changes.
- **`w35_01` 3-Way Flag Composition:** Composes `VJ_DS41_FUSE_ROUTER_GROUPS=1` (`-40` launches) + `VJ_DS41_AQL_CONCURRENT_MOE=1` (`80–120` relaxed barriers) + `VJ_DS41_FITQ_COPRUNE=1` (recovers 102 lost barriers on L3–36) + 112 B tiled router pairing.
- **`w35_02` 35-VGPR `vj_ds41_fitq_down_h128_m.hsaco`:** Card-0 `1.11×–1.13×` faster on M=8/10/12 shared, bit-exact.
- **`w36_04` `VJ_DS41_PROMPT_SEED_FAST=1` + `VJ_DS41_TTFT_VERIFY_M1=1`:** Cuts FITQ M=12 prefill dispatches `1,975 → 883/923` and cuts greedy TargetSeed TTFT `~41 → ~18 ms`.
- **`w36_06` `VJ_DS41_FITQ_FAST_PREFILL=1` (`vj_prefill_moe_fitq_t3.hsaco`):** Card-0 **`1.86×–2.25×` faster at B=128** (`38,525 tok/s/layer`, `39 VGPR`, `5.7 KB LDS`, 100% bitwise PASS).
- **Fable Pre-Benchmark Gatekeeper (`w36_gatekeeper_fable`):** All 4 patches applied (`fable_fixes.patch`, `bench_fixes.patch` → 10-arm SHA-gated `run_w36_global_bench.py`, `raw_m1_fixes.patch`, `launcher_fixes.patch`).

## 4. `w26_10` Fast DSpark-to-GIGA KD Alignment — Ready for Final `--stage fit` (~60s!)
- **Directory:** `/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w26/w26_10_fast_dspark_kd_align/`
- **Completed & Sealed:** `inputs.json`, `features.json` + `features.pt` (40/40 layers, 591s, 0 NaNs, 0 thermal trips), `targets.json` + `targets/` (40/40 layers, 463s, 0 NaNs, 0 thermal trips).
- **Fixes Applied in `fast_align.py`:** `72–73 °C` HBM thermal-duty guard + `w36_05` wide-HC FP32 fix (no repo `SHA256SUMS` touched).
- **Exact Command to Finish `--stage fit` (produces `fast-run/heal/overlay/draft.safetensors`):**
  ```bash
  cd /srv/dev-bulk/vj-ds41-swarm/s3_lanes_w26/w26_10_fast_dspark_kd_align
  VJ_CARD_BDFS=<pci-0c>,<pci-45>,<pci-48> VJ_GUARD_DIR=$HOME/local-ai/run \
    bash /srv/dev-bulk/vj-ds41-swarm/repo/tools/mri/pre_gpu_armor.sh --mark-end
  sleep 45
  env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$HOME \
    GIGA_CERTIFIED=1 OWNER_READY=1 VJ_ALLOW_GPU=1 \
    GUARD=/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w16/w16_4_giga_live_cert_script/owner_guard.sh \
    VJ_GUARD_DIR=$HOME/local-ai/run \
    VJ_CARD_BDFS=<pci-0c>,<pci-45>,<pci-48> \
    ./run_fast_dspark_align.sh --stage fit
  ```

## 5. Exact Next Steps for the New Session
1. **Finish `w26_10 --stage fit`** (~60s on Card 1) and verify `fast-run/fit.json` + `fast-run/heal/overlay/draft.safetensors`.
2. **Run Fable's Gated 10-Arm Global 3× MI50 Benchmark** (`/srv/dev-bulk/vj-ds41-swarm/s3_lanes_w36/run_w36_global_bench.py`, each arm in its own `gpuq run --cards 0,1,2` + `pre_gpu_armor.sh` + 45s cooldown):
   - `baseline_w33` → `lossless_w36` → `aligned_w36` → `coprune_aligned_w36` → `woa_pair12_w36` → `fast_prefill_w36` → `raw_m1_w36`.
3. **Bake All Live-Verified Winners** into `~/.local/bin/vegajet-ds41`, `HANDOFF.md`, `README.md`, and `DEEPSEEK-V41-MI50-RECIPE.md`.
4. **Next Big Structural Frontier (10× Walls):** Persistent Trunk Megakernel (15 ms intercept → ~5–8 ms), Dynamic Shortlist Injection + Real-Corpus KD / M=12 Dynamic Tree (Prose 150–200 / Code 250), FP8/INT8 BAR0 wire compression, and continuous batching (`slots=4..8`).

## 6. Policies & Safety Rails (Mandatory)
- **Astra Skill Policy + Hardware-First Rule:** Saved in `/srv/dev-bulk/vj-ds41-swarm/ASTRA_SKILL_POLICY.md` and `$HOME/.agents/skills/vegajet-mri-swarm-loop/SKILL.md`.
- **Rejected Candidates (Do Not Retry):** `w32_02` (`ffn_boundary_to_next`, 0 launches saved on SOL V2), `w32_04` `RAW_FUSE_BRIDGE=1` (20× bridge recompute regressed live `66.14 → 61.72`), `w33_01` (`fitq_t3_guq_m`, `0.20×–0.98×` Card-0), `w35_02` `t3_gu_m` (`62 VGPR / 6 sgpr_spills`), `w35_03` `gu_shared=1` (`114.1` vs `108.0 µs`), `w36_01` (`trunk_sol`, `0.50×–0.65×` Card-0), `w36_02` (`wob_moe`, Card-0 `hc` parity mismatch), `w36_03` (`M6_TURBO`, W4A8 `0.93×` Card-0).
- **Hard Safety Rails:** `--arena-gib <= 30.2`, `Swap == 0 B`, `TMem < 65 °C` pre-load / `< 75 °C` running, `>= 42s` cooldown between cold loads, always `gpuq run` + `VJ_ALLOW_GPU=1` + `ARMOR_ALLOW_DESKTOP_PSI=1`, never bypass `gpuq` or `HOLD` manually.
