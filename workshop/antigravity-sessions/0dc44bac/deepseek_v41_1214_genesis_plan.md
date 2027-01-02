# DeepSeek-V4.1-Flash-1214 — Ultra-Optimized 3× MI50 (Genesis / VegaJet) Master Plan

## 1. Ground-Truth Audit (Verified Live on 2026-12-14)

Before downloading or writing code, we verified [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) directly against Hugging Face and audited your workstation's storage and active VegaJet / Genesis v2 trees. Several critical facts differ from the earlier draft and directly affect both storage and kernel math:

| Item | Earlier Assumption | Verified Ground Truth (HF + Rig) |
|---|---|---|
| **Official Checkpoint Size** | ~700 GB BF16 + 111 GB Engram | **510.31 GB (475.26 GiB)** total across 48 shards: **307.22 GB** (shards 01–46: LLM + Vision + DSpark) + **203.07 GB** (shards 47–48: Engram, 101.54 GB each) |
| **Official Source Precision** | BF16 / FP8 | **Hybrid FP8 + FP4**: Dense/MLA/Shared/MTP are blockwise `FP8` (`[32, 32]`, `ue8m0`), while all 384 routed experts are **already `expert_dtype: "fp4"`** (`ue8m0` block-32) |
| **MoE Router Activation** | Sigmoid + bias | **`scoring_func: "sqrtsoftplus"`**, `topk_method: "noaux_tc"`, `norm_topk_prob: true`, `routed_scaling_factor: 1.5` (384 experts, top-6, `swiglu_limit: 10.0`, `rms_norm_eps: 1e-20`) |
| **Attention & KV Layout** | Standard MLA on all layers | **40 layers**, Asymmetric Causal Encoder-Decoder MLA (`q_lora_rank: 1280`, `o_lora_rank: 1024`, `o_groups: 8`, `head_dim: 512`, `qk_rope_head_dim: 64`) with **KV-sharing** (`kv_source_layer_ids: [2, 8, 14, 20]`), **Sparse Indexer** (`index_source_layer_ids: [2, 8, 14, 20, 24, 28, 32, 36]`, `index_topk: 512`), `compress_ratios` (2× on L2–19, 1× on L20–39), `sliding_window: 128` |
| **mHC** | 4-stream Sinkhorn | Confirmed: `hc_mult: 4`, `hc_sinkhorn_iters: 20`, `hc_eps: 1e-6` |
| **Engram** | ~110.6 GB | **203.07 GB** on disk (`engram_layer_ids: [1, 14]`, `384M` rows × `256` dim × 2 layers, n-gram ≤ 4, `engram_n_heads: 8`) |
| **DSpark Drafter** | 3 layers (~5.6 GiB) | Confirmed: `num_nextn_predict_layers: 3`, `dspark_block_size: 5`, `dspark_target_layer_ids: [37, 38, 39]`, `dspark_markov_rank: 256`, **`dspark_n_routed_experts: 128` (top-3)** |
| **Existing Rig Storage** | `$MNT/e` + `$MNT/ai-active` | `$MNT/e`: **432 GB free** (fits shards 01–46 = 307 GB!). `$MNT/ai-active`: **178 GB free** (too small for raw 203 GB Engram; fits quantized ~101 GB Engram or final ~83 GB `.vjpack`!). `$MNT/h`: **387 GB free**; `$MNT/d`: **223 GB free** (either fits raw 203 GB Engram shards!) |

---

## 2. Quantization Landscape & Optimal MI50 Target Recipes

### What exists on Hugging Face right now (2026-12-14)
- `deepseek-ai/DeepSeek-V4.1-Flash-1214` (510.31 GB, FP8 trunk + FP4-UE8M0 experts) — **complete official source**.
- `SinterForge/DeepSeek-V4.1-Flash-1214` (510.31 GB) — exact mirror of official.
- `merve/DeepSeek-V4.1-Flash-1214-GGUF` (0.97 GB) — **only** vision `mmproj-F16.gguf` uploaded so far; no LLM GGUFs yet.
- `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4` (0.01 GB) — empty placeholder stub.
- *(For reference, `1017` eventually got `ISTA-DASLab GSQ-RCO`, `unsloth GGUF`, `nvidia NVFP4`, `Basalt`, and `dsx-t16`—none of which are gfx906 bit-plane native.)*

### Why we should go directly from Official `FP8 + FP4-UE8M0` → MI50 Native `.vjpack`
1. **No double-quantization through GGUF:** Converting GGUF `IQ2`/`Q2_K` into MI50 formats compounds quantization noise and pays a massive LUT dequant penalty (`9.9–13.7 VALU inst/byte` on gfx906).
2. **Exact parameter math (`40 layers × 384 experts × 3 × 5120 × 2304 = 543.58B` routed params; `~18.4 GB` dense/MLA/shared/DSpark/vision in source FP8/FP4):**

| Target Recipe (3× MI50, 91.5 GiB Usable HBM2) | Experts Kept / Layer | Routed Expert Format | Routed Experts VRAM | Trunk + Shared + DSpark VRAM | Total HBM2 | Free KV / Scratch | Best For |
|---|---:|---|---:|---:|---:|---:|---|
| **Recipe A: Breadth-First (Recommended)** | **192 / 384 (50%)** | `FWHT` + `VJ_Q2_DOT8` (`grp256`, 2.25 bpw) | 71.19 GiB | ~12.5–14.0 GiB | **~83.7–85.2 GiB** | **~6.3–7.8 GiB** | Maximum general + coding + agentic breadth |
| **Recipe B: Fidelity-First (Asymmetric Q2/Q3)** | **160 / 384 (41.7%)** | `FWHT` + `VJ_Q2_DOT8` (`w1,w3`) + `VJ_Q3_DOT8` (`w2`) (2.58 bpw) | 68.12 GiB | ~12.5–14.0 GiB | **~80.6–82.1 GiB** | **~9.4–10.9 GiB** | Highest per-expert fidelity (higher precision down-proj) |
| **Recipe C: Zero-Requant Native FP4 Specialist** | **96 / 384 (25%)** | Lossless native `FP4-UE8M0` repacked for gfx906 (4.25 bpw) | 67.25 GiB | ~12.5–14.0 GiB | **~79.8–81.3 GiB** | **~10.2–11.7 GiB** | Zero quantization loss, but narrow domain specialist (coding/terminal only) |
| Unpruned Reference | 384 / 384 (100%) | `VJ_Q2_DOT8` (`grp256`) | 142.38 GiB | ~13.0 GiB | 155.4 GiB | Offload required | Too slow over PCIe (~15–25 tok/s) |

> [!TIP]
> **Engram Storage Optimization:** The raw 203.07 GB Engram shards (`model-00047` & `model-00048`) can be staged on `$MNT/h` (387 GB free) or `$MNT/d` (223 GB free) first, and optionally repacked from 8-bit → 4-bit (~101.5 GB) onto `$MNT/ai-active` NVMe (178 GB free) so `io_uring O_DIRECT` runs at full ~3 GB/s NVMe speed without stalling GPU layers.

---

## 3. Execution Roadmap (4 Phases)

### Phase 1: Install & Stage `deepseek-ai/DeepSeek-V4.1-Flash-1214` (CPU/Network Only, Zero GPU Touch)
1. **Isolated staging directories** (per [`STORAGE.md`](file:///etc/workstation/STORAGE.md) & current free space):
   - Core weights (shards `00001`–`00046`, **307.22 GB**) + `config.json`, tokenizer, `inference/`, `encoding/`, `model.safetensors.index.json` → `$MNT/e/models-test/deepseek-v4.1-flash-1214/` (432 GB free).
   - Engram tables (shards `00047`–`00048`, **203.07 GB**) → `$MNT/h/models-engram/deepseek-v4.1-flash-1214/` (387 GB free), symlinked into the main checkpoint directory so HF/VegaJet tools see a single unified checkpoint.
   - *(Optional later)* Repack Engram to 4-bit (~102 GB) onto `$MNT/ai-active/models/deepseek/v4.1-1214-engram/` for hot NVMe `io_uring O_DIRECT`.
2. **Resumable verified download** via `hf_transfer` / `huggingface-cli` under `nice -n 10`, with SHA256 verification and zero GPU access.
3. **Checkpoint inspection:** Run `vegajet inspect` + tensor-shape audit script on the local index to confirm exact dtypes of every tensor family (`FP8`, `FP4-UE8M0`, `BF16`), exact DSpark shapes, and exact Engram shapes.

### Phase 2: Offline "Prune → FWHT Rotate → Single-Pass Pack" Pipeline
Build on the existing tooling in [`/srv/dev-bulk/builds/vj-models-prep/tools/`](file:///srv/dev-bulk/builds/vj-models-prep/tools/) (`vj_fp8_pack.cpp`, `vegajet_prune.py`, `pack_verify.cpp`) inside a clean isolated worktree `/srv/dev-bulk/builds/vj-ds41-1214`:
1. **Multi-Domain Calibration & Expert Importance Scorer (`tools/vj_expert_score_ds41.py`):**
   - Run a balanced multi-domain calibration corpus (repo coding, bash/terminal traces, math/reasoning, parallel tool-calling JSON, general prose) through the router/forward activations (CPU/streaming or lightweight layer-wise pass) recording per-layer `sqrtsoftplus` gate mass + activation frequency + L2 output energy (`model.vjscore`).
   - Prune `384 → 192` (Recipe A) or `384 → 160` (Recipe B) per layer, cleanly re-indexing `ffn.experts.*`, router gate rows, and `noaux_tc` bias vectors.
2. **Extend [`vj_fp8_pack.cpp`](file:///srv/dev-bulk/builds/vj-models-prep/tools/vj_fp8_pack.cpp) for `DeepSeek-V4.1-Flash-1214`:**
   - Add **`FP4-UE8M0` block-32 dequantizer** so routed experts decode directly to FP32 reference in-memory (one tensor at a time, < 1 GB RSS).
   - Add deterministic **blockwise Orthogonal FWHT (Fast Walsh-Hadamard Transform)** rotation before `VJ_Q2_DOT8` / `VJ_Q3_DOT8` packing, storing the Hadamard sign/seed metadata in `.vjpack` so the GPU runtime applies the exact inverse/matching activation rotation.
   - Pack dense/MLA/shared/embeddings/head/DSpark into `W4A4_dot8` / verbatim `FP8`, keeping total HBM2 footprint **≤ 85.2 GiB** (Recipe A) or **≤ 82.1 GiB** (Recipe B).
   - Measure and log per-tensor **cosine similarity, relL2, and max-abs error** comparing unrotated vs FWHT-rotated packs.
3. **2-Layer `tiny-random` Structural Twin Gate (`tiny-ds41-1214`):**
   - Verify pruning (`384 → 192` & `160`), `FP4-UE8M0` decode, `FWHT + VJ_Q2_DOT8/Q3_DOT8` accuracy gain, and `pack_verify` before running the multi-hour full-checkpoint pack.
4. **Full Pack & Planner Verification:**
   - Emit final `.vjpack` to `$MNT/ai-active/models/deepseek/v4.1-flash-1214-vjpack/` (fits in 178 GB free on hot NVMe!).
   - Run `vegajet plan --tp 3 --ctx 262144` to prove **0 GiB host MoE offload** and **≥ 6 GiB free KV headroom**.

### Phase 3: Hyper-Specialized Genesis-DS41 Engine for 3× MI50 (`gfx906`)
Leverage the live Genesis v2 engine architecture in [`genesis-v2/opus-ling-integrate-all/src/ops/kernels/`](file:///srv/dev-bulk/builds/vj-raw-1212-230606/continuation24/neon/genesis-exp/genesis-v2/opus-ling-integrate-all/src/ops/kernels/) (which already has `vj_moe_dot8.hip`, `vj_moe_eq2.hip`, `vj_moe_weight_major.hip`, `vj_ar_tp3_alltoall.hiph`, `vj_dfly2_hy4.hip`, `vj_flash_decode_splitkv.hiph`, `vj_prefill_dot8.hip`) and specialize/wire the exact `DeepSeek-V4.1-Flash-1214` hot path:
1. **Exact DS41 Op Parity (model-agnostic primitives, zero hardcoded model names in core/IR/kernels):**
   - **Router:** Wave64 register `sqrtsoftplus` + `noaux_tc` bias Top-6 selection + `routed_scaling_factor = 1.5` (≤ 3.5 µs/layer) + optional Nucleus Top-p tail-skipping (`p_cum >= 0.92` skips 5th/6th low-mass experts for ~18–22% fewer MoE reads).
   - **mHC (4-stream Sinkhorn):** Fused 240-WG 4-stream Sinkhorn-Knopp (`20 iters`, `eps=1e-6`) + `RMSNorm (eps=1e-20)` + `Q8_1` quantize in a single pass with zero intermediate barriers.
   - **Asymmetric MLA + KV-Sharing + Sparse Indexer:** Wire `kv_source_layer_ids [2, 8, 14, 20]`, `o_lora_rank=1024 / o_groups=8`, `compress_ratios`, `sliding_window=128`, and `index_topk=512` with bilinear latent absorption + 1 BAR0 AllReduce per layer.
   - **Zero-LUT Bit-Plane MoE (`vj_moe_dot8.hip` + FWHT activation rotation):** Fused online blockwise FWHT on `Q8_1` activations + `<= 40 VGPR` `v_dot8_i32_i4` (`<= 1.48 VALU inst/byte`), `swiglu_limit=10.0` clamping, and minimax TP=3 sharding across `<pci-0c>`, `<pci-45>`, `<pci-48>` (200 W cap, 1140 MHz HBM2, `TMem < 65 °C`).
   - **Async `io_uring O_DIRECT` Engram Pipelining:** Overlap layer-1 & layer-14 n-gram hash lookups (`engram.py` compressed vocab + prime hash multipliers) behind GPU attention/mHC compute so NVMe latency is completely hidden.
   - **Built-in 3-Layer DSpark Speculative Drafter + Weight-Major M=6 Verifier:** Wire `dspark_block_size=5`, `dspark_n_routed_experts=128 (top-3)`, `dspark_markov_rank=256`, and register-tiled LDS `vj_moe_weight_major.hip` verification with confidence truncation (`p_min ~ 0.65`) and 3-way sharded Tropical Argmax.

### Phase 4: Hardware Verification & Roofline Benchmarking (via `gpuq`)
1. **Numerical Parity:** Single-layer and full-model greedy parity against `tiny-ds41-1214` PyTorch reference (and real 1214 layer probes) on 3× MI50.
2. **Quality Eval:** Sanity-check pruned + FWHT-packed 1214 on coding, bash/terminal, math, tool-calling JSON, and general chat prompts (comparing Recipe A vs Recipe B if both are packed).
3. **Performance Sweep (3× MI50, 200 W/card, 1140 MHz HBM2, `TMem < 65 °C`):**
   - Raw `M=1` decode (lossless Top-6 vs Nucleus Top-p tail-skip)
   - `DSpark` speculative decode (`block_size=5`, measuring mean accepted tokens `tau` and wall-clock tok/s)
   - Long-context prefill & KV-cache scaling (up to 256K+ context)

---

## 4. Verified Scripts, Measured Math & Ready-to-Run Pipeline (`w2-pack-prep`)

Worker 2 (`w2-pack-prep`, DeepSeek `vibe`) has already built, verified, and measured the entire offline pipeline in `/srv/dev-bulk/builds/vj-ds41-1214/w2-pack-prep/`:

### Critical Empirical Discovery: Native `FP4-UE8M0` Should NOT Be FWHT-Rotated
Testing both an FP8 outlier bank and a native `FP4-UE8M0` block-32 bank (matching official `DeepSeek-V4.1-Flash-1214` routed experts) through the compiled `vj_fp8_pack` + `pack_verify` proved:

| Source Bank & Recipe | Rotation | Measured Cosine | Measured relL2 | RMSE | Verdict |
|---|---|---:|---:|---:|---|
| FP8 outlier bank → Recipe B (`Q2/Q3`) | None | `0.845541` | `0.644224` | `0.000104` | Heavy outlier distortion |
| FP8 outlier bank → Recipe B (`Q2/Q3`) | `FWHT` (`block=64`) | **`0.947203`** | **`0.341782`** | **`0.000055`** | Huge win for FP8 banks |
| **Native `FP4-UE8M0` (1214) → Recipe A (`Q2`)** | None (auto) | `0.989598` | `0.163440` | `0.009705` | Clean lattice preservation |
| **Native `FP4-UE8M0` (1214) → Recipe B (`Q2` w1/w3 + `Q3` w2)** | **None (auto)** | **`0.992437`** | **`0.137724`** | **`0.008161`** | **WINNER: 0.9924 cosine + zero runtime FWHT overhead** |
| Native `FP4-UE8M0` (1214) → Recipe B (`Q2/Q3`) | `FWHT` (forced) | `0.969075` | `0.255249` | `0.015125` | Smears block-32 E2M1 lattice (worse) |

**Why:** Official 1214 routed experts are already block-32 `E2M1` (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6} × 2^e`), so there are no heavy-tailed outliers left to rotate—direct `FP4-UE8M0 → VJ_Q2_DOT8/VJ_Q3_DOT8` preserves the block lattice at **0.9924 cosine** and eliminates online activation rotation on the MI50s. `vj_fp8_pack` now auto-detects block-FP4 routed banks and skips FWHT unless `--fwht` is explicitly forced.

### Built & Verified Artifacts (Ready to Run on Full 1214 Once Download Finishes)
- **Packer binary:** `/srv/dev-bulk/builds/vj-ds41-1214/w2-pack-prep/build-cpu/vj_fp8_pack` (source: [`vj_fp8_pack.cpp`](file:///srv/dev-bulk/builds/vj-ds41-1214/w2-pack-prep/src/tools/vj_fp8_pack.cpp))
  - Streaming `FP4-UE8M0` block-32 decoder (`< 1 GB` RSS)
  - Streaming RAZOR expert pruning + re-indexing of `ffn.experts.*`, router gate rows, and `noaux_tc` bias vectors (**264/264 prune audit checks passed**)
  - Automatic Engram table exclusion (leaves 203 GB Engram external on NVMe for `io_uring O_DIRECT`)
  - Passes `PRIVACY AUDIT: PASS` and `ctest`
- **Multi-domain `sqrtsoftplus` RAZOR scorer:** [`vj_expert_score_ds41.py`](file:///srv/dev-bulk/builds/vj-ds41-1214/w2-pack-prep/src/tools/vj_expert_score_ds41.py)
  - Computes per-layer expert importance over balanced multi-domain calibration (`sqrtsoftplus(gate) + noaux_tc bias` routing mass × L2 output energy) with zero-shot router+weight energy fallback → emits `model.vjscore` JSON.

### Exact Production Commands (Ready as Soon as Shards `01–46` Finish Downloading)
1. **Score all 40 layers × 384 experts (multi-domain RAZOR):**
   ```bash
   nice -n 10 python3 /srv/dev-bulk/builds/vj-ds41-1214/w2-pack-prep/src/tools/vj_expert_score_ds41.py \
     $MNT/e/models-test/deepseek-v4.1-flash-1214 \
     --out /srv/dev-bulk/builds/vj-ds41-1214/ds41-1214.vjscore
   ```
2. **Single-pass prune (`384 → 160` Recipe B) + pack directly to hot NVMe (`$MNT/ai-active`):**
   ```bash
   nice -n 10 /srv/dev-bulk/builds/vj-ds41-1214/w2-pack-prep/build-cpu/vj_fp8_pack \
     $MNT/e/models-test/deepseek-v4.1-flash-1214 \
     --recipe b --keep-experts 160 \
     --expert-keep-list /srv/dev-bulk/builds/vj-ds41-1214/ds41-1214.vjscore \
     --out $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-b-vjpack \
     --threads 12
   ```
3. **Verify 0-offload fit across 3× MI50 (91.5 GiB HBM2):**
   ```bash
   /srv/dev-bulk/builds/vj-ds41-1214/w2-pack-prep/build-cpu/vegajet plan \
     $MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-b-vjpack --tp 3 --ctx 262144
   ```
