# W36 Master Integration Plan — Consolidated Fable + Astra Architecture (3× MI50 GIGA FITQ)

## 1. Consolidated Physics & Root Causes (Fable `w34_diag_01` + Astra `w34_diag_02/03/04`)
- **Verify step law:** `T_verify(M) ≈ 15 ms fixed + 2.1 ms × M`. The per-row FITQ slope (`2.1 ms` vs `1.49 ms` floor) is already ~70% HBM2 BW, whereas the **fixed 15 ms trunk+glue intercept** (`~11.5` trunk packets/layer vs `~6` in Raw SOL) is **5× above its ~3 ms floor** (`B1`).
- **Prose64 bottleneck:** 80.3% of wall time is verify (`32 × 21.8 ms`), and at `1.78 tok/step` the 65%-BW practical ceiling is `127 tok/s`. Breaking **150–200 tok/s** requires BOTH cutting the 15 ms intercept (`Lane A`) AND lifting DSpark acceptance `0.85 → 2.0–3.0+` (`w26_10` KD alignment via `VEGAJET_DSPARK_DRAFT_OVERLAY`).
- **Code64 bottleneck:** Lives in the **M=5–6 tier** (`~31 ms`, `B5`), which missed the M=4/M=12 Astra kernel winners (`Lane D`), plus `VJ_DS41_FITQ_COPRUNE=1` already hit **149.34 tok/s** even while missing 102/120 relaxed barriers (`w35_01` fixes that!).
- **Repeat128 bottleneck:** Already **291.32 tok/s** lossless (`39.9 ms/step`). Reaching **350+ tok/s** (`<= 33.2 ms/step`) requires cutting `-6.7 ms` from the M=12 verify step (`Lane A` + `w35_01` + `w35_02` `fitq_down_h128_m` + `woa_pair12`).
- **Raw M=1 bottleneck:** GIGA streams **165.4 MB fewer** major weight bytes/rank/token than Recipe E Q3 (`2.978 GB` vs `3.144 GB`), so `110–120 tok/s` is physically reachable. W33 Run 3 proved `RAW_FUSE_BRIDGE=1` (20× bridge recompute) regressed `66.14 → 61.72 tok/s` — **BAN `RAW_FUSE_BRIDGE=1`**, use `w35_03`'s Card-0-verified zero-recompute **`VJ_DS41_FITQ_RAW_FUSE_STAGE0=1`** (`-40` launches, `-3.68 µs/layer`) + `VJ_DS41_FITQ_RAW_BRIDGE=1` + `VJ_DS41_RAW_CONCURRENT_MOE=1` + `VJ_DS41_FITQ_COMBINE_PAIR=1`.
- **Cold Prefill & Warm TTFT (`B2`/`B3`/`F4`):** FITQ `prompt_seed` emits **1,975 packets vs 921** for identical M=12 rows (`Lane B`), and `RAGGED_SOL` is gated off when `dspark_on` so every request pays a `41 ms` scalar TargetSeed (`F4`).

## 2. Non-Conflicting Ownership Map (Zero Changes Fighting Each Other)

| Layer / Stage | Owner | Exact Files / Flags | Must Compose With |
|---|---|---|---|
| **Already Merged Baseline (W31–W35)** | Merged | `w32_01` CoPrune (`VJ_DS41_FITQ_COPRUNE=1`), `w32_03` Raw concurrent (`VJ_DS41_RAW_CONCURRENT_MOE=1`), `w32_05` `VJ_DS41_FITQ_COMBINE_PAIR=1`, `w33_02` `VJ_DS41_FITQ_FUSE_W4_ACT=1`, `w33_03` `VEGAJET_DSPARK_DRAFT_OVERLAY`, `w35_01` 3-way composition (`FUSE_ROUTER_GROUPS + AQL_CONCURRENT_MOE + COPRUNE`), `w35_02` 35-VGPR `fitq_down_h128_m.hsaco`, `w35_03` `VJ_DS41_FITQ_RAW_FUSE_STAGE0=1`, `VJ_DS41_ENGRAM_DIR` NVMe override | All W36 lanes |
| **Verify Attention Entry (HC-Pre + RMS + Quant)** | `w36_01` (Lane A1) | `VJ_DS41_VERIFY_TRUNK_SOL=1` (fuses `pmc_hc + micro_rms + dense_quant`, `-80..120` launches/step) | Does NOT touch `wob_ar`/MoE/M6-tier/`prompt_seed` |
| **Verify Attention Exit (`wob_ar_v6` + `moe_prep`)** | `w36_02` (Lane A2) | `VJ_DS41_VERIFY_WOB_MOE_FUSE=1` (fuses `moe_prep` into `wob_ar_v6` epilogue, `-40` launches/step) | Composes cleanly BEFORE `w35_01`'s router/groups/MoE tail |
| **Verify M=5–6 Tier Dispatch** | `w36_03` (Lane D) | `VJ_DS41_VERIFY_M6_TURBO=1` (promotes M=12/M=4 winners onto M=5–6 Code tier) | Composes with `w35_01` + `w36_01` + `w36_02` |
| **Prefill `prompt_seed` + Warm TTFT** | `w36_04` (Lane B+F4) | `VJ_DS41_PROMPT_SEED_FAST=1` (`1,975 → 921` packets) + `VJ_DS41_TTFT_VERIFY_M1=1` | Isolated to prefill/seed path |
| **DSpark KD Alignment (`w26_10`)** | `w36_05` (Lane F) | Fix Layer-22 NaN in `w26_10/fast_align.py` → run `features → targets → fit` → `draft.safetensors` | Loaded via `VEGAJET_DSPARK_DRAFT_OVERLAY` |
| **Already-Built Runtime Levers (A/B in Bench)** | Coordinator | `VJ_DS41_ROUND_POLICY_V2=1`, `woa_pair12`, `VJ_DS41_FUSE_ROUTER_GROUPS=1 + VJ_DS41_AQL_CONCURRENT_MOE=1` | Zero code changes needed |
| **Daily Driver Hygiene (`F2`, `F3`, `F5`, `F6`, `F7`)** | Pre-Bench Fable + Coordinator | Set `VJ_DS41_ENGRAM_DIR=$MNT/ai-active/...`, unset `VEGAJET_PREFIX_CACHE_DECODE` (enable chat-EOS capture), remove dead `VJ_DS41_ZERO_HOST`, default `temperature=0` on fast-head DS4.1, create NVMe prefix spill dir | Baked into `~/.local/bin/vegajet-ds41` |

## 3. Mandatory Pre-Benchmark Gate (Before Final 3× MI50 Run)
1. **Card-0 Silicon Screen** every new `.hsaco` (`w36_01/02/03`) — reject any kernel that fails strict `<= 40/48 VGPR` gate or regresses Card-0 A/B.
2. **Merge & Build** ONE unified `build-gpu/vegajet` + regenerate 3-column `build-gpu/hsaco/SHA256SUMS` (`sha256  size  name`).
3. **Run Fable Pre-Benchmark Gatekeeper Agent (`claude -p --model fable`)** directly over the merged repo + `run_w36_global_bench.py` + `vegajet-ds41` to verify 100% of this plan was implemented, catch any silent flag conflict / fallback / regression, and **directly fix any remaining BS** before rebuilding and running the real 3× MI50 benchmark!
4. **Final Global 3× MI50 Live Benchmark:**
   - **Arm 1 (Lossless W36):** All verified lossless flags + NVMe Engram (Prose64, Code64, Repeat128, exact `output_sha256`!).
   - **Arm 2 (Lossless W36 + Aligned DSpark):** Arm 1 + `VEGAJET_DSPARK_DRAFT_OVERLAY=.../draft.safetensors` + `VJ_DS41_ROUND_POLICY_V2=1` (exact target `output_sha256`!).
   - **Arm 3 (Opt-In Turbo W36):** Arm 2 + `VJ_DS41_FITQ_COPRUNE=1` (with `w35_01`'s 120 relaxed barriers restored!).
   - **Arm 4 (Raw M=1 W36):** `--spec off`, NVMe Engram + `VJ_DS41_RAGGED_SOL=1` + `VJ_DS41_FITQ_RAW_BRIDGE=1` + `VJ_DS41_FITQ_RAW_FUSE_STAGE0=1` + `VJ_DS41_RAW_CONCURRENT_MOE=1` + `VJ_DS41_FITQ_COMBINE_PAIR=1` (`RAW_FUSE_BRIDGE=0`!).
