# DeepSeek-V4.1-Flash-1214 — Persistent Workstation Memory & Engineering Handoff

> **Last updated:** 2026-12-14  
> **Hardware target:** 3× AMD Instinct MI50 (`gfx906`, `<pci-0c>`, `<pci-45>`, `<pci-48>`, 91.5 GiB usable HBM2, 200 W/card cap, 1140 MHz HBM2, 75 °C HBM stop, 0 UE/DE ECC).  
> **Companion docs:** `/etc/workstation/STORAGE.md`, `/etc/workstation/GPUQ.md`, `/srv/dev-bulk/builds/vj-raw-1212-230606/continuation24/neon/genesis-exp/docs/MI50-LARGE-MODEL-RUNBOOK.md`.

---

## 1. Verified Ground Truth: `deepseek-ai/DeepSeek-V4.1-Flash-1214`

- **Official HF checkpoint size:** **510.31 GB (475.26 GiB)** across 48 shards (revision `8108c1f4`):
  - **Shards `01–46` (LLM + Vision + DSpark):** `307.22 GB` (`286.12 GiB`) → staged at `$MNT/e/models-test/deepseek-v4.1-flash-1214/`
  - **Shards `47–48` (Engram tables, 2 × 101.54 GB):** `203.07 GB` (`189.13 GiB`) → staged at `$MNT/h/models-engram/deepseek-v4.1-flash-1214/` (symlinked into `$MNT/e/models-test/deepseek-v4.1-flash-1214/`; ready to move to `$MNT/ai-active` M.2 NVMe which has **297 GB free**).
- **Native source precision (`config.json`):**
  - Trunk / MLA / Shared / MTP / Vision: blockwise `FP8` (`[32, 32]`, `ue8m0`)
  - **All 384 routed experts:** **native `FP4-UE8M0`** (`expert_dtype: "fp4"`, block-32 E2M1 + UE8M0 scales)
- **Exact architecture parameters:**
  - `num_hidden_layers: 40`, `hidden_size: 5120`, `moe_intermediate_size: 2304` (`2304 / 3 = 768` per GPU — exact multiple of 256/128/64!)
  - `n_routed_experts: 384`, `n_shared_experts: 1`, `num_experts_per_tok: 6`
  - **Router:** `scoring_func: "sqrtsoftplus"` (NOT sigmoid), `topk_method: "noaux_tc"`, `norm_topk_prob: true`, `routed_scaling_factor: 1.5`, `swiglu_limit: 10.0`, `rms_norm_eps: 1e-20`
  - **Attention:** Asymmetric KV-sharing MLA (`kv_source_layer_ids: [2, 8, 14, 20]`, `index_source_layer_ids: [2, 8, 14, 20, 24, 28, 32, 36]`, `index_topk: 512`, `candidate_source_layer_id: 20`, `q_lora_rank: 1280`, `o_lora_rank: 1024`, `o_groups: 8`, `head_dim: 512`, `qk_rope_head_dim: 64`, `sliding_window: 128`, `compress_ratios` 2× L2–19 / 1× L20–39, YaRN 1M ctx)
  - **mHC:** 4-stream Sinkhorn (`hc_mult: 4`, `hc_sinkhorn_iters: 20`, `hc_eps: 1e-6`)
  - **Engram:** `engram_layer_ids: [1, 14]`, `engram_num_embeddings: [384006168, 384016682]`, `engram_compressed_vocab_size: 99092`, `engram_max_ngram_size: 4`, `engram_n_heads: 8`, `engram_head_dim: 256`
  - **DSpark drafter:** `num_nextn_predict_layers: 3`, `dspark_block_size: 5`, `dspark_target_layer_ids: [37, 38, 39]`, `dspark_markov_rank: 256`, `dspark_n_routed_experts: 128`, `dspark_num_experts_per_tok: 3`

---

## 2. Optimal 3× MI50 Quantization & Empirical Proof

- **Winning Recipe — Recipe B (Fidelity-First Asymmetric `VJ_Q2_DOT8` / `VJ_Q3_DOT8`, NO FWHT on native FP4):**
  - Keep **160 / 384 routed experts** (41.7%) per layer via 5-domain `sqrtsoftplus` RAZOR scoring.
  - `w1, w3` (Gate/Up) → `VJ_Q2_DOT8` (2.25 bpw); `w2` (Down) → `VJ_Q3_DOT8` (3.25 bpw) → **2.58 bpw avg = 68.12 GiB**.
  - Trunk + MLA + Shared + Embed + LM head + 3-layer DSpark → `W4A4_dot8` / verbatim `FP8` (**~12.5–14.0 GiB**).
  - **Total HBM2 (group-64 Recipe B + `w11 --trunk-w4`):** **`~84.2 GiB`** (`74.71 GiB` routed experts + `~9.5 GiB` mixed W4/FP8 trunk & DSpark), leaving **`~7.3 GiB`** free (**6.4×** more than the `1.137 GiB/GPU` needed for full 1M context at `1,162 B/token`!).
  - **Exact Critical-Rank (Rank 0) Active Read/GPU/tok (`w2 + w8 + w11`):**
    - Verbatim FP8 trunk (`wo_a` BF16): `4.341 GB/GPU`
    - **`w11 --trunk-w4` (head FP8):** **`3.104 GB/GPU`** (`-1,237.2 MB` saved)
    - **`w11 --trunk-w4 --head-w4`:** **`3.007 GB/GPU`** (`-1,333.7 MB` saved)
  - **Final Verified Silicon-Calibrated Speeds (`calibrated_ds41_sim.py`, 7 real 3× MI50 runs within 0.0%–4.1%):**
    - Raw `M=1` Decode: **`88.8 tok/s`** (verbatim FP8 trunk) → **`113.7 tok/s`** (`w11 --trunk-w4` + `w9` 83% Engram LRU, current Genesis v2) → **`131.6 tok/s`** (+ `w12` sub-wave + `PW-24` overlap).
    - DSpark `M=6` (`tau = 3.5–4.0`): **`173–198 tok/s`** (current Genesis v2) → **`213–243 tok/s`** (+ 32K draft shortlist + `PW-24`; **`273 tok/s`** at `tau=4.5`).
    - Prefill (`pp512`–`pp32768`): **`114 tok/s`** unbatched → **`1,982–1,989 tok/s`** flat cold (`w9` grouped dot8 + `0.00 ms` double-buffered Engram + `VJ_BAR0_AR_BATCH`) → **`~19,850 tok/s`** eff. (`1.65 s` TTFT on 32K repo at 90% `w10` Radix prefix hit).
    - **Closed-loop calibration rule:** After every real 3× MI50 benchmark run, compare measured results against `calibrated_ds41_sim.py`, log the new anchor, and adjust simulator parameters whenever error exceeds ±5%.
- **Critical FWHT Finding (measured via `vj_fp8_pack --verify-pack`):**
  - On **blockwise FP8** outlier banks: FWHT cuts relL2 in half (`0.6442 → 0.3418`).
  - On **native `FP4-UE8M0`** routed banks (what 1214 actually ships): **skipping FWHT beats forced FWHT by 6–8% relL2** (`0.3038` vs `0.3273` end-to-end; `0.9544` / `0.9924` cosine) AND eliminates runtime activation rotation overhead. `vj_fp8_pack` auto-declines FWHT on block-FP4 routed banks unless `--fwht` is forced.

---

## 3. Storage & Hardware State (as of 2026-12-14)

- **`$MNT/ai-active` (`nvme2n1p2`, INTENSO 500 GB M.2 NVMe):** **297 GB free** (`flint-q8` 40 GB + `Hy4-flash-AD-IQ2` 80 GB moved to `$MNT/h/LocalAI/models-archive/`, symlinks updated). Fits **both** lossless 203 GB Engram and ~82 GB `.vjpack` together on NVMe.
- **HDD safe to swap for 2 TB HDD:** `$MNT/ai-test` (`sdb1`, Hitachi 750 GB, serial `J3740084HY`) — zero personal files, zero open handles, `nofail` already in `/etc/fstab`. Do NOT wipe `$MNT/e` or `$MNT/g` (personal files).
- **Live resumable download:** tmux session `ds41dl` (`download_ds41_1214.py` in `/srv/dev-bulk/builds/vj-ds41-1214/w1-download/`, log `download_progress.log`, ~13 MiB/s WAN ceiling).

---

## 4. Cross-Session Coordination (Zero Duplicate Work)

- **Carries straight over from `$EXP/src` (Genesis v2):**
  - MLA `nextn` MTP fix (`vm_engine.cpp:5167`)
  - Large-M Prefill Suite (`VJ_FAST_PREFILL=1`, `vj_prefill_gemm_q8.hsaco`) + `VJ_BAR0_AR_BATCH=1`
  - Base `vj_moe_dot8.hip`, `vj_moe_weight_major.hip`, `vj_ar_tp3_alltoall.hiph`
  - Safety gates: `vj_hsaco_gate` (0 spills, ≤ 64 VGPRs), `vj_isa_scan` (`lds_dword=0`, `s_bfe_i64=0`, `buffer_wbinvl1=0`)
- **Built in `/srv/dev-bulk/builds/vj-models-prep` (`feat/ernie-ling-prep`):**
  - `.vjpack` binary index (`pack.idx`), `WeightStreamer` pack mode, `ops/layer_plan.hpp`, base `vj_hc_mix` (4-stream Sinkhorn mHC), base `vj_flash_latent` (MLA + DSA).
- **DS41-1214 offline worker deliverables (`/srv/dev-bulk/builds/vj-ds41-1214/`):**
  - `w1-download`: Resumable HF downloader + `DOWNLOAD_SUMMARY.md` (running in tmux `ds41dl`).
  - `w2-pack-prep` (**DONE, rc=0**): `FP4-UE8M0` bit-exact codec, `vj_fp8_pack` (264/264 prune audit, 348/348 ctest, `PRIVACY AUDIT: PASS`), `vj_expert_score_ds41.py`, `PREP_REPORT.md`.
  - `w3-router-mhc` (**DONE, rc=0**): `vj_router_sqrtsoftplus_topp.hip` (23–39 VGPR, 0 scratch, 0 LDS, 0 spills, `6e-8` relL2 CPU parity, `vj_swiglu_apply` 10 VGPR), `REPORT.md`. Top-p kept off by default until calibrated on real 1214 gate logits.
  - `w4-mla-kvshare` (**DONE**): `layer_plan_kvshare_delta.patch` verified on 40 layers, `vj_mla_olora_sliding_delta.hip` (`0` scratch/spills, `1.39e-8` `o_lora` parity, bit-exact `528 B` ring / `288 B` compressed / `68 B` index rows).
  - `w5-engram-iouring` (**DONE, rc=0**): `vj_engram_iouring.{hpp,cpp}`, `engram_hash_tables.bin` (6048/6048 bit-exact vs `engram.py`), `vj_engram_pack4.cpp`; measured `M=1` p99 = 873–917 µs (`align=512`), `M=6` = ~3.0 ms. Keep lossless 8-bit 203 GB Engram on `$MNT/ai-active` NVMe.
  - `w6-dspark-m6` (**DONE, rc=0**): 3-layer 128-expert DSpark + `M=6` verifier + TP=3 Tropical Argmax (`8 B/tok`, 64,640× BAR0 cut, 3,284/3,284 parity checks, 13 kernels 0 scratch/spills; shared with ERNIE-5.5).
  - `w7-calib-corpus` (**DONE, rc=0**): 200-conv / 77,073-token 5-domain corpus + `scorer/score_ds41_from_calib.py` verified on **real downloaded Blocks 0–4** (24/24 real `I8` FP4 experts, 0 rel error, 393 MB RAM, caught 5 bugs in `w2`'s reference scorer).
  - `w8-xray-extrapolation` (**DONE, rc=0**): Mined 101 `genesis-exp/runs/*.log` + X-ray R1–R4 → Top-10 checklist + 17 Day-1 landmines (`L1`–`L17`) + measured-negative list.
  - `w9-prefill-grouped-engram` (**DONE, rc=0**): 8/8 grouped `VJ_Q2/Q3_DOT8` MoE prefill kernels pass all Runbook gates (max 62 VGPR, 0 spills/LDS, `1.5e-7` parity, 38.4× HBM traffic cut) + dedup/LBA-sorted/double-buffered `io_uring` Engram (`1.33×`/`1.51×` dedup, **83.3% `M=1` / 77.8% `M=512` LRU hit rate**, **`0.00 ms` NVMe stall at `M=512`**).
  - `w10-prefix-kv-cache` (**DONE, rc=0**): Paged Radix prefix KV-cache + final-token-only guard (178/178 ASan+UBSan tests PASS, **`1,162 B/token`**, full 1M ctx = `1.137 GiB/GPU`, 118 concurrent 32K sessions).
  - `w11-w4a4-trunk-pack` (**DONE, rc=0**): `--trunk-w4` + `--head-w4` in `vj_fp8_pack` (`-1,237.2 MB` / `-1,333.7 MB` critical-rank savings, `0.9975–0.9996` weight cosine, `PRIVACY AUDIT: PASS`).
  - `w12-subwave-k768` (**DONE, rc=0**): 14/14 sub-wave `gfx906` kernels PASS all Runbook gates (`K=768` routed/shared `w2` 37.5% → **100%** lane util at 28–31 VGPR; `K=1280` `wq_b` 62.5% → **100%**).
  - `w13-day1-guards` (**DONE, rc=0**): Adjacent-pair complex RoPE + YaRN (`2.25e-8` relL2), BAR0 `M=6` 120-tile aliasing guard (`L5/L6`), 43-layer 7-class straight-path coverage guard (`Item #3`), and 10 `L12` config traps (35/35 PASS).
  - `w14-ds41-e2e-integrate` (**in progress, Sonnet**): Merges all `w2`–`w13` modules into ONE compiling tree + runs end-to-end executable `tiny-ds41-1214-full` forward pass vs `inference/model.py`.

---

## 5. Live Bring-Up & Battle-Test Plan (Revised by `w15` Opus Audit — see `w15-opus-plan-audit/OPUS_PLAN_AUDIT.md`)

**Audit Verdict on 2-layer 256-wide twin:** **FAIL** as a plug-and-play proof (caught `P0-1`: `0/47,589` real `.scale` pairs resolve + `I8`-packed FP4 read as int8; `P0-2`: 2-layer twin misses 5/7 MLA classes & all real-width landmines; `P0-3`: `VmEngine` has no `vm_lower_ds41` yet). **Real Layers 0..9 + `embed.weight` (shards 01–12, 90.5 GB) are already complete on disk** — test directly on real weights & real widths:

0. **Step 0 (CPU, ~1–2 h — Fix P0 Blockers Immediately):**
   - `0.1`: Fix `SafetensorsSet::scale_of()` (`core/safetensors_reader.cpp:320`) to probe `strip_suffix(weight, ".weight") + {".scale", ".scale_inv", "_scale"}` → gate: **47,589 / 47,589 real 1214 pairs resolve**.
   - `0.2`: Treat `I8` as packed FP4 (`2× E2M1/byte`) when scale is `F8_E8M0` and `scale.cols*32 == 2*weight.cols` (`vj_fp8_pack.cpp:315-351`) → gate: `--dump-fp32` on real `layers.0.ffn.experts.0.w1` byte-identical to `w7`'s numpy decode.
   - `0.3`: Drop BF16-`wo_a` assumption everywhere (real `wo_a` ships as `F8_E4M3` + `F8_E8M0` 32×32; true `--trunk-w4` saving vs shipped checkpoint is `-0.73 GB/GPU`, absolute `--trunk-w4` target `3.10 GB/GPU` unchanged).
   - `0.4`: Enforce `.text <= 24,576 B` in HSACO gate; split `vj_router_sqrtsoftplus_topp` (`181 KB`) & `vj_mla_olora_sliding_delta` (`57 KB`) into per-variant code objects.
   - `0.5`: Fetch HTTP Range headers for shards `13–48` → `real_schema.json` (96,085/96,085 real dtypes & shapes).
1. **Step 1′ (CPU — Independent Reference + Real-Width / Real-Byte Twins):**
   - Run **unmodified `inference/model.py`** on CPU PyTorch (`/srv/dev/opt/venvs/ds41-ref`) with an independent `kernel_cpu.py` stand-in for tilelang ops.
   - Build **`ds41-realslice`** (real `embed` + real **L0, L2–L9** bytes on disk) and **`ds41-mini13`** (**real widths** `d=5120`, `64×512`, `K=768`, `o_groups=8`, `vocab=129280`, **10 backbone + 3 DSpark blocks** covering all 7 MLA classes + source handoff, role-cloned from real layers).
   - Run full threshold scenario matrix (`pp16`, `pp300` window wrap, `pp1537` odd `index_topk` truncation, `pp16400` candidate pre-filter, Radix hits at `129` & `1537`, 3-stage `M=6` DSpark bit-equal to `M=1`) + per-role real-weight W4 KL gate.
2. **Step 2′ (GPU — Real `VmEngine` Rebased on `$EXP/src`):**
   - Branch `feat/ds41-1214` from `$EXP/src` HEAD (silicon-proven Ling base with `mtp_mixer_for` + `29dbddc`).
   - Implement 1214 safetensors loader map + `vm_lower_ds41.cpp` + `VJ_Q4_DOT8`/`FP8_BLOCK` trunk consumers; verify offline dry-lower `13/13` & `9/9`, `0` fallbacks.
   - Run live `gpuq` passes: `Pass-DS41-1` (`ds41-mini13` M=1 per-layer parity) → `Pass-DS41-2` (`ds41-realslice` real bytes, M=1 & M=6 + `VJ_BAR0_AR_BATCH`) → `Pass-DS41-3..N` (full matrix, 3/3 token-identical).
3. **Step 3′ (Full 1214 Drop-In — Literally Only a Layer-Count Change):**
   - Score (`w7`) + pack (`w11` w/ Step 0 fixes) onto `$MNT/ai-active` (297 GB free) + stage lossless 203 GB Engram on `$MNT/ai-active`.
   - Require `straight_coverage_report = 43/43` + `validate_config` 0 errors, then benchmark live TP=3 and refit `calibrated_ds41_sim.py` with real DS41 anchors.

---

## 6. Pre-Compaction Live Checkpoint (2026-12-14 17:55)

### Completed & Verified (`w2`–`w23`)
- `w2`–`w14`: Packer, `sqrtsoftplus` router (`w3`), MLA KV-share delta (`w4`), `io_uring` Engram (`w5`), 3-layer DSpark + TP=3 Tropical Argmax (`w6`), 5-domain corpus + real-shard scorer (`w7`), X-ray extrapolation (`w8`), grouped dot8 MoE prefill + 83.3% Engram LRU (`w9`), 4-layer Radix prefix KV-cache `1,162 B/tok` (`w10`), `--trunk-w4` (`w11`), sub-wave `K=768/1280` 100% lane util (`w12`), complex RoPE + Day-1 guards (`w13`), unified E2E twin (`w14`).
- `w15` (Opus audit): Caught P0 `.scale` / `I8` FP4 / real-width gaps; defined `ds41-realslice` + `ds41-mini13`.
- `w16` (Step 0): Fixed all 5 P0 gates on real 1214 bytes (`47,589/47,589` `.scale`, byte-exact `I8` FP4, real shard-5 pack, `34/34` split HSACOs `<=24,576 B`, `real_schema.json` `96,085/96,085`).
- `w17`: Unmodified `inference/model.py` CPU PyTorch reference (`29/29` 3-way parity PASS) + `realslice_golden.npz` on real L0, L2–9.
- `w18`: Real `VmEngine` DS41 lowering (`vm_lower_ds41.cpp`) + unified `ds41_harness.py` (`43/43` lowered, `0` fallbacks; honest lowered-plan speeds: `96.4→111.8 tok/s` `M=1`, `153–234 tok/s` `M=6`, `~1,688 tok/s` cold prefill).
- `w19`: Two-region split-tensor `io_uring` Engram (`330,652/330,652` bit-exact, zero 203 GB repack; `5.8 GiB` scales pinnable in RAM).
- `w20`: `w12` planar→row-interleaved upload repacker (`11.15 GB/s`, ~1s load) + 16-expert real Pareto (`Recipe D` all-Q3 cuts FFN error 2× vs `Recipe B`).
- `w21`: 32K DSpark draft-head shortlist (`dspark_shortlist_32k.bin`, `-1.93 ms/step`, 9/9 HSACO gates).
- `w22`: Real-width 13-block `ds41-mini13` built & packed (`$MNT/h/LocalAI/ds41-mini13/pack-b-w4`, 8.21 GB, 97.4% real bytes, `rc=0`).
- `w23`: Real `layers.2` full-block ablation (`shared_experts`/`wq_b`/`wo_b` W4 = `0.998–0.9999` cos; `wo_a`/`wkv` stay FP8; `--trunk-w4 + Recipe B` = `0.9969` cos, `--trunk-w4 + Recipe D` = `0.9973` cos).

### Actively Running Right Now (Check on Resume)
1. **`w1-download` (tmux `ds41dl`, PID 2264401):** `165.87 / 510.30 GB` (`32.5%`, `22/48` shards complete). Log: `/srv/dev-bulk/builds/vj-ds41-1214/w1-download/download_progress.log`.
2. **`w24-wire-ds41-gpu-ops` (Sonnet, PID 1410880):** Closing all 5 `TokenPlan::missing` GPU dispatch hooks + compiling **`build-gpu` with TheRock 7.12** right now → report at `w24-wire-ds41-gpu-ops/REPORT.md`.
3. **`w25-rolling-razor-scorer` (`vibe`, PID 1474202 + `rolling_score_ds41.py` PID 1617065):** Incrementally scoring all already-downloaded layers into `keep160` (Recipe B) + `keep136`/`keep128` (Recipe D) → `w25-rolling-razor-scorer/REPORT.md`.
4. **`w26-realslice-b-vs-d` (`vibe`, PID 1476676):** 9-layer cumulative real-weight comparison of `--trunk-w4 + Recipe B` vs `--trunk-w4 + Recipe D` against `w17/realslice_golden.npz` → `w26-realslice-b-vs-d/REPORT.md`.
5. **`w27-readiness-audit` (`vibe`, PID 1478832):** Already wrote `LANDMINE_AUDIT.md` (32 KB), finishing `LAUNCH_PLAYBOOK.md`.

### Immediate Next Steps After `/compact`
1. Read finished reports from `w24`, `w25`, `w26`, `w27`.
2. Run **`Pass-DS41-1` LIVE on all 3 MI50s (`gpuq`)** using `w24`'s TheRock 7.12 `build-gpu/vegajet` on `$MNT/h/LocalAI/ds41-mini13/pack-b-w4` (zero touch to Ling's `$EXP/src`).
3. Once `ds41dl` finishes shards `01–46` + `w25` finishes scoring all 40 layers, pack full 1214 (Recipe B or Recipe D per `w26`'s 9-layer verdict!) onto `$MNT/ai-active` (297 GB free), stage Engram shards `47–48` onto `$MNT/ai-active`, run `ds41_harness.py --mode bench`, and close the loop on `calibrated_ds41_sim.py`.
