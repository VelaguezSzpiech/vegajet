# VegaJet DS4.1-1214 (3× MI50 gfx906) — Proven Moves & Dead Ends Briefing Card

**Hardware:** 3× AMD Instinct MI50 (`gfx906`, 60 CUs, Wave64, `1725 MHz sclk / 1140 MHz mclk`, symmetric `33.3/33.3/33.3%`, ~841 GB/s theoretical / ~715 GB/s empirical HBM2/card = `2.52 TB/s` aggregate, 8 MB L2/card, 64 KB LDS/CU).
**Targets:** Raw `M=1` -> **150+ tok/s (`<= 6.67 ms`)** (floor `~5.2 ms`); MTP/DSpark+Suffix -> **350–500+ tok/s** (`M=6` Verify floor `~9–11 ms`).
**Operating Law:** Speed-of-Light Interrogation — delete work to `0.00 ms` first, else demand **5×–15× clean-slate rewrites** on any bucket `>= 3×` above `(bytes / 715 GB/s + BAR0 floor)`. Never waste time tweaking kernels already `>= 65%` HBM2 unless deleting launches/barriers.

## Proven High-Leverage Moves (Transfer Across Raw, Verify & DSpark!)
1. **Local VRAM Kernarg Ring (`VJ_VRAM_KERNARG=1` `uc` + GTT AQL ring promoted):** Eliminated PCIe kernarg reads (`-0.82 ms` Raw, `-1.03 ms` M=6 Verify, `-0.54 ms` M=4 Verify). Always read shadow copies from host RAM, NEVER from WC VRAM (`core/kfd_runtime.cpp:2962` fix).
2. **Compact Persistent Verify GU (`w42b` `VJ_DS41_VERIFY_GU_COMPACT=1`, Card-0 proven):** 4-wave ballot dedup + descending-owner sort + 240×256T persistent striding (`40V`, `3.42 x4/wait`). Beat `v6` by **`1.17×–1.33×`** across ALL 8 `(M, U)` configs (`2.1×–3.0×` over `v5`), hitting **`540–602 GB/s`** at `U=18..24` (`100%` bit-exact). Note: at `M=6 U=10..12` drops to `315–352 GB/s` due to multi-owner tail-wave imbalance (needs Split-K or sub-block splitting for `U <= 12`).
2. **Pre-Quantize Activation Once Into Scratch + Multi-Row LDS Staging (`w43a`, `w42a`):** Eliminated 255/256 redundant Q8 conversions in `dspark_woa_w4` (**`6.61×`**, `345 -> 52 µs`) and lifted Raw `wo_a` to **`687 GB/s` (`2.27×`)** and `wo_b` to **`747.5 GB/s` (`1.60×`)** at `<= 36–40 VGPR` (6-wave!).
3. **64-WG Parallel Partial Reduction + Final Wave (`w43a`):** Crushed 1-WG argmax **`7.83×`** (`66.73 -> 8.53 µs`). Never leave 1-WG or `<60`-WG reductions on a 60-CU GPU!
4. **Strict `<= 40 VGPR` (6-wave) Streaming GEMVs + Batch `x4` Loads Before First `vmcnt`:** Lifted `k7_gu` from `0.29 -> 1.86` `x4/wait` (`536 -> 638 GB/s`, `1.678 ms` live = **84% HBM2**!).
5. **LDS Cliff Awareness on gfx906:** Keep `M <= 4` kernels `<= 12 KB` LDS (5+ WGs/CU) and `M = 5..6` `< 16.1 KB` LDS (`<= 15.8 KB` for 4 WGs/CU). Crossing `16.1 KB` halves occupancy!
6. **68–74 Packet Straight Prebaked AQL Replay (`VJ_DS41_DSPARK_ULTRA_V2=1`):** Cut 3-stage DSpark from `255 -> 74` packets and `6.88 -> 3.81 ms` (`563 B` exact).
7. **2-Second Card-0 Cold-L2 Microbench Gate (`vj_bench_*`):** Rotate `>= 4` non-aliasing weight images (>32 MB) to defeat MI50's 8 MB L2, verify bit-exact parity against scalar/baseline reference, and prove `>= 2×` speedup on Card 0 BEFORE any 3-card 88.6 GB cold load.

## Proven Dead Ends (DO NOT RE-TRY!)
- **>40-WG BAR0 AllReduce tiles (`w45b` `AR_V4` 60-WG):** Beat baseline `1.55×` on Card-0 local loopback, **BUT regressed `+10.1 ms` (`34.14 -> 44.27 ms`) on real 3× MI50 P2P BAR0** because 60 concurrent PCIe peer streams over Gen3 ×8 (card `<pci-45>`) cause 50% more BAR0 flag-poll contention! **LAW:** Keep BAR0 AR at `<= 40` tiles!
- **1-WG-per-head `M`-shared CSA (`w45b` `CSA_M_SHARED`):** `0.030×` (`33×` slower, `63 -> 2124 µs`) on Card-0 screen (only 21 WGs on 60 CUs + serial KV loop).
- **1-WG serial tail fusion (`w44b` `SHARD_ENGRAM_AND_TAIL`):** `0.43×` (`156 -> 363 µs/layer`) on Card-0 screen. Standalone `VJ_DS41_SHARD_ENGRAM_KV=1` WON (`+0.94 tok/s`, `+170 MiB/rank` freed, promoted!).
- **Cross-WG spin-waits / elections in `>60`-WG kernels on 60-CU MI50 (`w44a` Card-0 discovery!):** Launching 273–411 WGs where consumer WGs spin-wait on producer/election WGs holds CU slots hostage and cuts HBM2 BW in half (`255–283 GB/s` vs `638.5 GB/s` standalone `raw_wob`!). **LAW:** Either keep persistent grid `<= 60 WGs` (100% co-resident, 1 WG/CU) OR read the tiny `5–20 KB` activation vector from MI50's 8 MB L2 redundantly inside each WG (`~0.3 µs`!) with ZERO cross-WG spin-wait!
- **16-wave self-resetting arrival-counter CSA (`w43c` `CSA_V2`):** `0.052×` (`20×` slower, `43.8 -> 850 µs`) on Card-0 screen.
- **VRAM AQL Packet Ring (`VJ_VRAM_AQL_RING=1` + `VJ_VRAM_KERNARG=2` `nc`):** Live 40L A/B (`task-6661`, 100% bit-exact) was dead flat on Raw (`71.09` vs `71.03`) and `-0.61 ms` slower on M=6 Verify (`146.33` vs `148.26`) due to PCIe WC ring writes + HDP flush every batch. Keep promoted `VJ_VRAM_KERNARG=1` (`uc`) + GTT AQL ring!
- **Zero-LUT non-FWHT Q2 (`VJ_DS41_HYBRID_Q2_LAYERS` / `VJ_DS41_Q2_MOE_LAYERS`):** Produced gibberish AND on Card-0 `vj_bench_q2_moe` only gave `1.07×–1.15×` (`434/308/244 GB/s`, far below `1.4×`). Any future Q2 must use FWHT/Hadamard rotation + `x4` loads + offline cosine `>= 0.985` + live `ds41_quality_eval.py >= 95.0%`.
- **Zero-shot DLoop (`VJ_DS41_DSPARK_DLOOP=1`):** 0% Stage-2 acceptance.
- **Unconditional BAR0-wait L2 prefetch:** Pollutes L2 / stalls peer polling.
- **`VJ_AQL_RELEASE_NONE=1` / `ACQ_NONE=1`:** `AGENT` fences are already near-zero overhead.
- **180-WG `raw_down` with scratch/election overhead:** Regressed Card-0 compute (`1.134 -> 1.282 ms`, `0.885×`) vs baseline `k7_down`. Keep `raw_woa`, `raw_wob`, `raw_gu` decoupled from broken `raw_down`.
- **59×1024T mega-kernels (`45.8 KB` LDS -> 1 WG/CU):** Starves MI50 occupancy. Never sacrifice occupancy to fuse unrelated phases.
- **NEVER >40 BAR0 AR Tiles on 3× MI50 (`w45b` `AR_V4` proof):** 60-tile `AR_V4` beat 40-tile by `1.55×` in Card-0 loopback (`22.1 -> 14.2 µs`), **BUT regressed `+10.1 ms` (`34.14 -> 44.27 ms`) live** due to Gen3 ×8 (`<pci-45>`) PCIe BAR0 contention! Always keep BAR0 tiles `<= 40` (40 flag lines), and instead pack `uint4` (16-byte) contiguous BAR0 writes + higher wave count (`256–512` threads/WG) inside those 40 tiles!
- **NEVER Drop `SQ_WAVES` Below ~240 (`<4` waves/CU) on Streaming GEMVs (`w51a` `rocprofv3` proof):** Cutting `sol_dual` `208 -> 52` waves lost `-24%` (`21.1 -> 27.7 µs`), and cutting `k7_down` `236 -> 80` waves lost `-10%` (`28.1 -> 30.8 µs`). Small LDS bank conflicts (`<6,000` across 60–236 waves) are noise; ONLY huge LDS bank conflicts (`>50,000`, e.g. `down_v5_m12`'s `646,560` or `dspark_woa`'s `1.83M`) matter!
- **NEVER Re-Quantize Activations Inside Every GEMV WG (`w50a` `macro_dense` proof):** `vj_verify_macro_{w4a4,q8,w4a8}` regressed `0.30×–0.72×` vs `dense_v5` + separate `quant`! Keep pre-quantized scratch or fold `quant` into the *preceding* kernel (e.g. `router+gu_prep`, `CSA+prep+WoA`, `Qb+RoPE+KV`, `combine+AR` — all 5/5 WON `1.03×–1.34×`!).
- **Overlapped BAR0 Push (`k7_down` = `+9.8 µs` live) vs Non-Overlapped BAR0 Wait (`sol_mega` = `+38.1 µs` live):** Overlapping GEMV output tile completion directly into 40-tile BAR0 push is **`4×` cheaper** on live 3× MI50 P2P than running GEMV then waiting on a separate BAR0 kernel!
- **Raw inline-asm `buffer_load_*`/`global_load_*` or manual `s_waitcnt vmcnt(>0)`:** Mechanically banned by `tools/vj_strict_gate.py`.

## Current Speed-of-Light Walls (`W47_2` Raw `74.65 tok/s`, `W44`/`W49A` Verify `165.17`/`169.10 tok/s`, `W44D` DSpark `3.52 ms`)
- **Raw `M=1` (`13.280 ms` GPU / `13.40 ms` wall = `74.65 tok/s`, 399 launches, `95.2%` GPU):**
  1. `vj_ds41_sol_mega` (40×): **`2.698 ms`** (`67.4 µs/call`, `20.3%`, Card-0 `29.3 µs` -> **`+38.1 µs` cold BAR0 wait** + only 58 waves!) + `raw_wob` (40×): `0.854 ms` (`21.4 µs`) -> **combined `3.552 ms` (26.7%)!**
  2. `vj_ds41_raw_gu` (40×): `1.828 ms` (`45.7 µs`, ~80% HBM2) + `vj_ds41_k7_down` (40×): `1.517 ms` (`37.9 µs`, ~65% HBM2 + `+9.8 µs` overlapped AR).
  3. `vj_ds41_sol_dual` (40×): **`1.621 ms`** (`40.5 µs` live vs `21.1 µs` Card-0, `7,150 TCC_HIT` L2 thrash).
  4. `vj_ds41_sol_csa` (40×): **`1.204 ms`** (`30.1 µs` live vs `9.8 µs` Card-0 at pos=20, `__threadfence` + atomic last).
  5. `vj_ds41_sol_chain` (40×): `1.030 ms` (`25.7 µs`) + `raw_woa` (40×): `0.873 ms` (`21.8 µs`).
- **`M=6` (`34.14 ms` = `165.17 tok/s`) & `M=12` Verify (`64.42 ms` = `169.10 tok/s`, 824 pkts, `chunks=1`, `reuse=1`):**
  1. `gu_m12_compact` (`13.3 ms` on `M=12` — 2-pass Gate+Up!) & `down_v5_m12` (`646,560` LDS_BC!) & `hc_collapse_v2_m12` (scalar loads) -> **`w51b` attacking `-13.3 ms`!**
  2. `vj_ds41_verify_ar_post_m` (80×): **`5.74 ms` on `M=6` (`71.7 µs/call`), `~11 ms` on `M=12`!** Pushes strided 4-byte `push_pair_3` with half-WG idle + scalar 4-byte HC updates at `1.33` waves/CU! -> **`w52a` attacking with `uint4` 16 B BAR0 + `float4` HC (strictly 40 tiles)!**
  3. `824` packets -> **`w50a` (5/5 winning fusions: `-160..200` packets, drop `macro_dense`!)**.
- **DSpark V3 3-Stage Draft (`3.52 ms` wall, 53 packets, `readback=0.00 ms`):** `submit_drain = 3.44 ms` (`M=4` Chat verify is `29.24 ms` = 89.3% of step time!).
