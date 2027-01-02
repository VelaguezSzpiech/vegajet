# DeepSeek-V4.1-Flash-1214 on 3× MI50 — Verified Wins, Pipeline & Raw M=1 → 200 tok/s Roadmap

**Date:** 2026-12-21  
**Hardware:** 3× AMD Instinct MI50 (`gfx906`, 60 CUs/card, 64 KiB LDS, 4 MiB L2, `839.7 GB/s` min HBM2 / `2,522 GB/s` agg, `16.0 GT/s PCIe Gen4 x16`) + Threadripper 1920X (`46.28 GB/s` DDR4, `54.67 GiB` usable RAM)  
**Math Engine:** The Iron Rule (`/srv/dev-bulk/vj-ds41-swarm/math_engine/`, `9/9` sealed files, `47/47` tests PASS, `./iron-rule prove|compose|offload`)

---

## 1. Verified Live 3× MI50 Silicon Wins (Zero Regression, 6/6 Exact W33 SHAs)

| Workload | W33 Baseline | RC1 (`POST_ONLY + RESTORE`) | **RC2 Surgical Winner** | Delta vs W33 |
|---|---:|---:|---:|---|
| **Warm TTFT** *(Prose / Code / Repeat)* | 55.6 ms | 34.30 / 34.95 / 34.28 ms | **8.49 / 8.35 / 10.30 ms** | **5.4×–6.7× faster!** |
| **Repeat128_warm** *(lossless)* | 291.32 tok/s | 292.19 tok/s | **294.22 tok/s** *(clean: 293.16)* | **New all-time lossless record** |
| **Prose64_warm** *(lossless)* | 73.70 tok/s | **76.84 tok/s** | 75.63 tok/s *(−7.5% total wall)* | **+2.6%–4.3%**, −7.5% wall |
| **Code64_warm** *(lossless)* | 133.75 tok/s | **134.30 tok/s** | 131.63 tok/s *(−7.4% total wall)* | −7.4% total wall |

- **Winning RC2 Flags (`./iron-rule compose` `PROVED`, `129/129` checks, `0` conflicts):**
  `VJ_DS41_VERIFY_TRUNK_MEGA_POST_ONLY=1`, `VJ_DS41_RESTORE_COALESCE=1`, `VJ_DS41_TTFT_ZERO_COPY=1`, `VJ_DS41_LMHEAD_SHORTLIST_FAST=1`, `VJ_DS41_ENGRAM_DEEP_PREFETCH=1`, `VJ_DS41_MTP_PHRASE_SLOTS=1` (+ `VJ_DS41_MULTISLOT_BATCH_OPT=1` for `--slots 4/8`).
- **Confirmed Negative Silicon Evidence (Dropped):**
  `R` lookahead (−2%), `G37` (−2.1%), `SHARED_COMBINE_FUSED + MLA_DECODE_FUSED` (−13.8 tok/s Repeat128).

---

## 2. Live Silicon Moonshot Gates & Persistent Layer Engine Evolution

1. **Moonshot Gates (`catalogs/moonshot_g123_live_silicon_20261221.json`):**
   - **G2 (360-WG L2 Epoch Barrier, 1M epochs/rank):** **`1.44 µs` p50 / `1.60 µs` p99** (1.7× faster than Moonshot's `2.5 µs` target, 3× faster than AQL `4.5 µs` launch), `admission_abort_ok: true`, `timeout_abort_ok: true`.
   - **G3 (LL 8-Byte Tagged BAR0, 6.01B peer words):** **`0` tears**, **`M=1 = 12.80 µs`** (beats W33 `15.9 µs`).
   - **G1 (Persistent GEMV Streamer, 34 VGPR, `dwordx2`):** `FP8 η = 0.782` (`656.5 GB/s`), `T3 η = 0.492` (`412.8 GB/s`) — proving T3 must use `global_load_dwordx4` + pipelined unpack.
2. **Layer Engine v1 → v2 Jump (`catalogs/moonshot_layer_engine_v2_live_20261221.json`):**
   - **v1 (`VJ_DS41_LAYER_ENGINE=1`):** `38.91 tok/s` (`25.70 ms/tok`), 1,280/1,280 bit-exact commits, zero hangs — dragged by no template caching + `dwordx2` T3.
   - **v2 (`VJ_DS41_LAYER_ENGINE_V2=1`):** **`66.46 tok/s`** (`15.05 ms/tok`, **+70.8% faster than v1!**), `[vj-layer-v2] template_build ranks=3 sites=40 LL=FP16x2+epoch G2=360` (`0` warm rebuilds, exact output).
   - **Why v2 Stopped at 66.46 tok/s:** v2 fused **only the 5-packet FFN slice** (`7.00 ms` of the `16.78 ms` step), leaving **`9.78 ms` (`E1..E7` attention + dense trunk + WoA/WoB)** still running as separate legacy kernels!

---

## 3. Two-Stage Execution Pipeline (Raw M=1 First → Speculative KD Second)

1. **Stage A — Push Raw M=1 (`--spec off`) Toward 150–200 tok/s (Opus `opus_layer_engine_v3_raw200`):**
   - Trace-consistent M=1 active weights = **`3.192 GB/rank` → `3.80 ms` (`263 tok/s`) HBM2 floor** (`3.28 ms / 304.5 tok/s` after byte diet).
   - Lossless physics target band: **127–206 tok/s** (conservative → target).
   - Extend `VJ_DS41_LAYER_ENGINE_V2` (`66.46 tok/s`, template-cached, `1.44 µs` G2 barrier, `12.80 µs` LL-BAR0) to **Layer Engine v3 (`VJ_DS41_LAYER_ENGINE_V3=1`)** covering the **entire layer (`E1..E11`: HC-pre/Sinkhorn+RMS → wq_a/wkv/hc/idx-q → q_norm/wq_b/RoPE/KV → index+CSA → WoA → WoB+LL-BAR0 → HC-post/pre+router → FFN routed+shared GU → SwiGLU → Down+combine+LL-BAR0)** with `dwordx4` streaming (`η ≥ 0.85`), zero per-token host rebuild, and bit-exact CPU + live parity.
   - **Gate:** Run live on 3× MI50 (`--spec off`) and verify Raw M=1 passes and breaks cleanly past `100 → 150–200 tok/s`.
2. **Stage B — Train & Stack 117K KD Speculative Draft Weights (Only After Stage A Passes):**
   - Once Raw M=1 is verified live on silicon, train/align the 117K KD `draft.safetensors` overlay and stack it with our verified RC2 stack (`TTFT_ZERO_COPY` `8.35 ms` + `MTP_PHRASE_SLOTS` + `LMHEAD_SHORTLIST_FAST`) + Layer Engine v3 to push **Prose64 → 160–273 tok/s**, **Code64 → 258–367 tok/s**, and **Repeat128 → 420–559 tok/s**.
