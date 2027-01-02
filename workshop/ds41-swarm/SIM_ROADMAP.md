# DeepSeek-V4.1-Flash-1214 (40L Recipe D + Real 203 GB Engram) — Recalibrated Simulator Roadmap

> **Measurement vs. Projection Rule:** Rows labeled **Measured** are real 3× MI50 (gfx906, TP=3, 1140 MHz HBM2) silicon runs. All "What-If" rows below `v10` are **simulator projections** from `/srv/dev-bulk/builds/vj-ds41-1214/calibrated_ds41_sim.py` — never claimed as hardware speed until live-verified post-reboot.

---

## 1. Simulator Calibration Against Real 3× MI50 Silicon (10 Runs, All Within ±0.0%–4.1%)

| Model & Run (Real 3× MI50 Silicon) | Measured | Predicted | Error |
|---|---:|---:|---:|
| Qwen4-35B M=1 (Dec 8) | 9.80 ms | 9.76 ms | -0.4% |
| Qwen4-35B M=2 (Dec 8, +MTP) | 12.11 ms | 12.12 ms | +0.1% |
| Hy4-Flash M=1 (Genesis v2) | 12.35 ms | 12.86 ms | +4.1% |
| Hy4-Flash M=6 verify (Gen2) | 52.60 ms | 52.86 ms | +0.5% |
| Hy4-Flash PW-24 (41L opt) | 7.68 ms | 7.66 ms | -0.2% |
| Hy4-Flash p5 prefill (Gen2) | 63.40 ms | 64.30 ms | +1.4% |
| Hy4-Flash p136 prefill (p19) | 2057.3 ms | 2057.7 ms | +0.0% |
| **DS41-1214 40L `v8` (`0844d78`, 776 lnch, `TAG_MRI=1`)** | **21.50 ms** | **21.89 ms** | **+1.81%** |
| **DS41-1214 40L `v9` (`e5b9dd8`, 776 lnch, `TAG_MRI=0`)** | **19.96 ms** | **20.40 ms** | **+2.20%** |
| **DS41-1214 40L `v10` (`0b88a8b`, 696 lnch, `TAG_MRI=0`)** | **19.42 ms** | **19.79 ms** | **+1.91%** |

---

## 2. Exact 40L Recipe D Weight Census & `trunk_gemv_b` Replication Audit

Total active HBM weights read per GPU per token (`M=1`) on `v10`: **`3.625 GB/GPU`**:
- **`trunk_gemv_b` (162 calls, `3.55–3.66 ms` measured):** `1.625 GB/GPU` (`444 GB/s` effective)
  - `40× wq_a` (`1280×5120`, FP8, replicated): `262 MB/GPU`
  - `40× wkv` (`512×5120`, FP8, replicated): `105 MB/GPU`
  - **`40× wq_b` (`32768×1280`, W4, REPLICATED across all 3 GPUs!):** **`944 MB/GPU`** (`~1.57 ms` alone! Sharding `wq_b` + CSA across TP=3 cuts `944 -> 315 MB/GPU`, saving `-1.66 ms` and `-0.63 GiB/rank` VRAM!)
  - `40× wo_b` (`5120×8192`, W4, TP=3 K-strip sharded): `315 MB/GPU`
- **`olora_wo_a_fp8` (40 calls, `2.15 ms` measured, TP=3 sharded):** `0.476 GB/GPU`
  - **CPU-only FP8 → W4 (`VJ_Q4_DOT8` g32) probe on real 40L weights:**
    - `L0`: weight cos `0.9966`, GEMV out cos **`0.9952`** (`relL2 = 0.0981`)
    - `L10`: weight cos `0.9961`, GEMV out cos **`0.9952`** (`relL2 = 0.0986`)
    - `L19`: weight cos `0.9958`, GEMV out cos **`0.9951`** (`relL2 = 0.0993`)
    - `L39`: weight cos `0.9956`, GEMV out cos **`0.9951`** (`relL2 = 0.0994`)
  - Upload-time W4 quantization (`VJ_DS41_WOA_W4=1`, zero repack) halves `wo_a` bytes (`476 -> 256 MB/GPU`), saving **`~-1.10 ms`** and **`~220 MiB/rank`** VRAM.
- **`k7_moe` (40 layers, 1 shared W4 + 6 routed Q3 g64, TP=3):** `1.344 GB/GPU` (`k7_gu 1.71 ms + k7_down 1.64 ms = 3.35 ms`, `~401 GB/s` incl. BAR0 AR).
- **`router_r3k6` (40 calls, `136×5120` BF16):** `0.056 GB/GPU` (`1.34 ms` measured = only `41 GB/s` — huge fusion/coalescing headroom!).
- **`head.weight` (1 call, W4 TP=3):** `0.124 GB/GPU` (`0.25 ms` measured = `496 GB/s`, already near roof).

---

## 3. Ranked What-If Ablation Table (40L Raw `M=1` — Simulator Projections)

| Rank | Lever (Env Toggle / Lane) | Modeled Δ ms | Cumulative Step ms | Projected tok/s | Status |
|---:|---|---:|---:|---:|---|
| 0 | Measured `v10` baseline (`696` launches) | — | 19.79 ms (19.42 meas) | 50.5 (51.5 meas) | **Live Verified** |
| **#1** | Head-shard `wq_b` (`944 -> 315 MB/GPU`) + CSA TP=3 | **-1.66 ms** | 14.39 ms (stacked) | ~69.5 tok/s | Wave-12 architectural lane |
| **#2** | Kill bytecode/misc (`idx_select` + `fp4_row` + `vm_ffn` + `vm_index`) | **-1.30 ms** | 16.94 ms (stacked) | ~59.0 tok/s | **Spawning `w11-kill-vm-ffn-and-idx`** |
| **#3** | Move 2: Layer-boundary fusion (Attn→FFN `w10-fuse-layer-boundary` `-0.66 ms` + FFN→Attn + RMS pair `-1.19 ms`) | **-1.85 ms** | 13.20 ms (stacked) | ~75.8 tok/s | **`w10-fuse-layer-boundary` running** |
| **#4** | Opt-in upload-time W4 `wo_a` (`VJ_DS41_WOA_W4=1`, `cos=0.9952`) | **-1.10 ms** | 12.10 ms (stacked) | ~82.6 tok/s | Opt-in post-Move-2 |
| **#5** | `w9-fuse-k7-quant-and-rms` (`K7_FUSE_Q=1` + `FUSE_WO_Q=1`, `-80` launches -> `616`) | **-0.89 ms** | 18.90 ms | ~52.9 tok/s | **Merged (`3c2bf03`), building/gating** |
| **#6** | Fused/coalesced `router_r3k6` (`1.34 -> 0.45 ms`, `VJ_DS41_ROUTER_FUSED=1`) | **-0.89 ms** | 16.05 ms (stacked) | ~62.3 tok/s | **Spawning `w11-router-fused-r3k6`** |

*(To break past `~85–100 tok/s` Raw `M=1` toward `130–150 tok/s`, active MoE weight bytes must drop from `Q3` to `Q2` or dynamic Top-p expert skipping.)*

---

## 4. Simulator-Projected 40L 3-Layer DSpark (`M=4` vs `M=6`) & Zero-Tax Suffix Cascade
*(Models real 136-expert top-6 unique-expert union growth: `E[u(4)] = 21.8` experts = `3.63×`, `E[u(6)] = 31.1` experts = `5.18×`, with `15%` wave-ballot dedup savings.)*

| Base Raw `M=1` Regime | Prose DSpark `M=4` (`τ=2.6`) | Prose DSpark `M=6` (`τ=3.6`) | Code/Agent Suffix `M=4` (`τ=3.6`, 0 draft tax) |
|---|---:|---:|---:|
| Current `v10/v11` (`~54 tok/s`, `18.5 ms`) | **72.2 tok/s** (`36.0 ms` cycle) | **75.9 tok/s** (`47.4 ms` cycle) | **108.8 tok/s** (`33.1 ms` cycle) |
| Post-Move-2 + Bytecode (`~75 tok/s`, `13.3 ms`) | **91.9 tok/s** (`28.3 ms` cycle) | **94.6 tok/s** (`38.1 ms` cycle) | **141.8 tok/s** (`25.4 ms` cycle) |
| Full Stack + W4 `wo_a` (`~98 tok/s`, `10.2 ms`) | **109.7 tok/s** (`23.7 ms` cycle) | **110.8 tok/s** (`32.5 ms` cycle) | **173.1 tok/s** (`20.8 ms` cycle) |

> **Key Simulator Insight:** Because `M=6` grows unique active experts from `21.8 -> 31.1` (`+43%` MoE HBM traffic), **`M=4` (`<= 12 KiB` LDS `vj_ds41_verify_m4`) achieves ~96% of `M=6`'s Prose throughput with much lower verify latency and zero LDS cliff** — making `M=4` the ideal Day-1 post-reboot target!

---

## Wave-12 Real-Tensor Probes & Calibrated `P_MIN × M` Sweep (2026-12-16)

### 1. Real-Tensor FP8 → `VJ_Q4_DOT8` (`g=64`) Cosine Gate (Recipe D Pack)
Measured directly on `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d/pack-0000.vjdata` (read-only):
- **`attn.wq_a.weight`** (`40× 1280×5120`, 262 MB): `0.995747 – 0.996263` -> **PASS (`>= 0.995`)**
- **`attn.wkv.weight`** (`40× 512×5120`, 105 MB): `0.995167 – 0.996051` -> **PASS (`>= 0.995`)**
- **`attn.wo_a.weight`** (`40× 8192×4096`, 1.34 GB): `0.995352 – 0.996230` -> **PASS (`>= 0.995`)**
- **`layers.1.engram.wkv.weight`** (`25600×6144`, 157 MB): `0.995596` -> **PASS (`>= 0.995`)**
- **`layers.14.engram.wkv.weight`** (`25600×6144`, 157 MB): `0.988322` -> **KEEP FP8 (`< 0.995`)**
- **`mtp.0.main_proj.weight`** (`5120×15360`, 78.6 MB): `0.995982` -> **PASS (`>= 0.995`)**

### 2. Per-Layer 0..39 Routed Expert Q3 → Zero-LUT `VJ_Q2_DOT8` (No FWHT) Sensitivity
Full 40-layer table saved in `/srv/dev-bulk/vj-ds41-swarm/Q2_SENSITIVITY_REPORT.md`:
- 40-layer mean cosine: `w1=0.95543`, `w3=0.95487`, `w2=0.95601` (`2/40` layers `>= 0.960` mean: `L31, L39`; `11` layers `>= 0.955` on `w1/w3` for hybrid Q2/Q3: `L1, L3, L6, L10, L11, L13, L15, L19, L20, L37, L38`).

### 3. Calibrated Simulator Sweep: `VEGAJET_DSPARK_P_MIN` × `M=3..6` + Suffix `M=6..12`
Using `calibrated_ds41_sim.py` (`raw=12.10 ms` = `82.6 tok/s` post-Track-1 projection, `draft_3stage=1.80 ms` fast draft):
- **Prose (`alpha=0.68`):** Optimal **`M=3..4`, `P_MIN=0.55–0.65`** -> **`95.2–96.6 tok/s`** (`M=4` stays `<= 12 KB` LDS with 1 draft pass).
- **Code (`alpha=0.84`):** Optimal **`M=4`, `P_MIN=0.55`** -> **`120.0 tok/s`** (`tau=3.14`, `cycle=26.16 ms`), beating `M=5` (`118.6`) and `M=6` (`116.8`) because `M=4` matches 1 full 3-stage DSpark pass and bounds unique routed experts.
- **Zero-Tax Suffix Cascade (`0.00 ms` draft):** Single lean `M=6` pass hits **`152.3 tok/s`** (`alpha=0.92`, `tau=4.92`); chained `M=8/10/12` passes (`4+4`, `6+4`, `6+6`) are reserved strictly for high-confidence `SUFFIX_ONLY` exact-copy streaks (`alpha >= 0.98`).

---

## Wave-13 Hardware Premise Correction & Symmetric 2.52 TB/s Turbo Ceiling (2026-12-16)

### 1. Hardware Premise Correction (Symmetric 3× MI50 HBM2)
- Per `01-RIG-PERMANENT-POLICY-2026-12-11.md`, **all 3 MI50s run at 1140 MHz / ~841 GB/s HBM2** (`2.52 TB/s` aggregate, `33.3% / 33.3% / 33.3%` symmetric). Card `<pci-45>` is NOT slower on HBM2 — only its PCIe link is Gen3 ×8.
- **`VJ_DS41_MINIMAX_AUTO=1` and `VJ_DS41_MINIMAX_TP3=1` are DISABLED** in `READY_POST_REBOOT.sh` (skewing `34.3/31.3/34.3` overloads GPUs 0 & 2 on symmetric cards). Freed VRAM from `VJ_DS41_TRUNK_ALL_W4=1` (`WOA_W4 + QKV_W4 + L1.engram.wkv + mtp.main_proj`, ~`550+ MiB/rank` freed) is banked strictly as extra KV cache / verify headroom!

### 2. Symmetric `841 / 841 / 841 GB/s` Wave-13 Turbo Projections (Simulator Only — Not Measured Silicon)
| Config (Symmetric `33.3/33.3/33.3%`, Fast 2-bit Draft Head `1.25 ms`) | Raw ms | Raw tok/s | DSpark `M=4` Code (`tau=3.14`) | Suffix `M=6` Code (`tau=4.92`) |
|---|---:|---:|---:|---:|
| Wave-12/13 Lossless + `TRUNK_ALL_W4` (6/6 experts, Q3) | `11.00 ms` | **`90.9`** | **`130.9 tok/s`** | **`169.2 tok/s`** |
| + `VEGAJET_DS41_MAX_EXPERTS=5` (`-16.7%` MoE reads) | `10.44 ms` | **`95.8`** | **`135.6 tok/s`** | **`175.3 tok/s`** |
| + `VEGAJET_DS41_MAX_EXPERTS=4` (`-33.3%` MoE reads) | `9.88 ms` | **`101.2`** | **`140.7 tok/s`** | **`181.8 tok/s`** |
| + `VJ_DS41_HYBRID_Q2_LAYERS` (13 safest `w1/w3`) + `MAX_EXPERTS=4` | `9.46 ms` | **`105.7`** | **`144.7 tok/s`** | **`187.0 tok/s`** |
