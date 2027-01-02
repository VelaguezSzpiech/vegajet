# Stage 1 Empirical Probe Report: AMD HRX Loom (`ROCm/hrx-system` & `loom-fun`) on `2× MI50 (gfx906)`

**Date:** 2026-11-22  
**Workspace:** `$MNT/coding/projects/mi50-clean/loom-probe/`  
**Hardware:** `2× AMD Instinct MI50 32 GB` (`gfx906`, Wave64, 60 CUs each; `<pci-45>` @ 1080 MHz, `<pci-48>` @ 1140 MHz)

---

## 1. Empirical Compatibility Verdict (Two Hard Questions)

| Check | Command Run | Empirical Result |
| --- | --- | --- |
| **Device discovery (`libamdf`)** | `./venv/bin/amdf-info` | Sees both MI50s (`amdgpu://0`, `amdgpu://1`, `gfx906 (GCN), 60 compute units`), `62.7 GiB` host RAM. |
| **Compiler target (`gfx906`)** | `./venv/bin/loom-compile /tmp/p.loom --target=amdgpu:gfx906 --output=/tmp/p.hsaco` | **FAIL:** `loom/src/loom/target/arch/amdgpu/target_info.c:162: INVALID_ARGUMENT; AMDGPU target 'gfx906' is not supported`. Only RDNA3/3.5/4 (`gfx1100`, `gfx1151`, `gfx1200`, `gfx1250`) and CDNA3 (`gfx942`) are supported. |
| **HAL runtime execution** | `./venv/bin/loom-run /tmp/p.loom --device=amdgpu://0` (and `hip://0`, `vulkan://0`) | **FAIL:** `runtime/src/iree/hal/driver/amd/driver.c:843: NOT_FOUND; no AMD endpoint matches the selected family and path` (no `hip` driver registered; `gfx906` rejected by AMD HAL driver). |
| **Multi-GPU (`2× MI50`) splitting** | Source audit of `loom-fun/unsloth-Qwen3.8-Flash-Next-loom` & `hrx-system` | **NOT SUPPORTED for `qwen4exp`:** All kernels in `unsloth-Qwen3.8-Flash-Next-loom` hard-code `amdgpu.target<gfx11-generic> {subgroup_size = 32}` (Wave32 RDNA) and single-device unified-memory Strix Halo (`gfx1151`), with no multi-GPU `TP=2` AllReduce sharding. |

**Stage 1 Decision:** Do **not** fight unsupported RDNA-only Loom paths. Immediately pivot to **Stage 2** using our verified bare-metal `/dev/kfd` HSA AQL engine (`$MNT/coding/projects/mi50-clean/kfd-engine/`), importing every algorithmic win extracted from `loom-fun/unsloth-Qwen3.8-Flash-Next-loom`.

---

## 2. Algorithmic & Kernel Wins Extracted from `loom-fun/unsloth-Qwen3.8-Flash-Next-loom`

1. **Zero-`SOLVE_TRI` On-GPU Gated DeltaNet Recurrence (`program/kernel/gdn.loom` & `gdn_fusion.loom`):**
   - `qwen4exp` has 36 GDN layers (`0,1,2, 4,5,6, ..., 44,45,46`), `16` K-heads, `48` V-heads (`key_head = head % 16`), `head_k = 128`, `head_v = 128`, `conv_kernel = 4`.
   - Persistent state layout `[48, 128, 128]` FP32 (`3 MiB/layer`, `108 MiB` total across 36 layers).
   - **Register-resident recurrence:** A wave retains `4` V-columns (`[4 × 128/WaveSize]` FP32 elements/lane) strictly in VGPRs across tokens — zero global/LDS state traffic inside the recurrence loop, completely eliminating `llama.cpp`'s CPU `GGML_OP_SOLVE_TRI` sync stall!
   - **High-precision decay near 1.0:** Uses a 5-FMA Horner polynomial for `exp(log_decay)` when `|log_decay| <= 0.0625` (truncation error `< 9e-11`), preventing exponential drift on persistent GDN states.
   - **Fused QKV conv1d + SiLU + Q/K L2-norm** (`gdn_fusion.loom`) and **fused RMSNorm + sigmoid(z) gate** (`gdn_gate`).
2. **Hyper-Connections (`program/kernel/hyperconnection.loom`):**
   - 4-stream residual (`[tokens, 4, 2560]` = `10240` wide), per-stream RMSNorm, rank-320 down-projection + 4 residual injection rows fused into one kernel pass.
3. **Zero-VRAM-Waste PLE Lookup (`program/kernel/ple_lookup.loom`):**
   - `per_layer_token_embd.weight` (`[160, 320001536]`, `IQ4_NL`, `90 B/row`, `27 GiB` total) only accesses `16` hash-selected rows per token (`1,440 B/token`)!
   - Direct-mapped hot-row cache + compact pinned staging lets the GPU dequantize the 16 `IQ4_NL` rows directly with `< 5 µs/token` overhead and zero `27 GiB` VRAM waste.
4. **Fused MoE Expert Gate+Up+SwiGLU (`program/kernel/experts.loom`):**
   - `512` experts, `top-10` active + `1` shared expert (`ffn = 640`, `hidden = 2560`).
   - Computing `gate` and `up` in the same wave reads the input activation vector once and emits SwiGLU-activated intermediate values directly.
5. **Sparse QSA Attention (`program/kernel/qsa_attention.loom`):**
   - Only 12 attention layers (`3, 7, ..., 47`), `24` Q heads, `2` KV heads, `head_dim = 256`, `rope_dims = 64` (NeoX), QK-norm, fused Q gate, and `4`-head QSA block indexer with paged 64-token K/V tiles.
