# TorchSpec-VegaJet Audit (`lightseekorg/TorchSpec` @ `0ace5e0`)

Date: 2026-12-29
Upstream commit: `0ace5e01560c21c10b1c756a284d03ccd2792533` (`docs: add TorchSpec v2 (#277)`)
Local fork: `/srv/dev/projects/torchspec-vegajet` (symlinked at `/srv/ai/projects/torchspec-vegajet`)
Target ROCm venv: `/srv/dev/opt/venvs/rocm-kl-lora` (`Python 3.12.3`, `torch 2.8.0+rocm6.3`, `transformers 5.27.1`, `safetensors 0.8.0`, `accelerate 1.16.0`, `numpy 2.5.5`, `pyyaml 6.0.5`, `pydantic 2.14.4`).

---

## 1. Offline Replay Schema (`torchspec/offline/dataset.py`)

TorchSpec v2 supports two on-disk replay backends under `<offline_data_path>/`:
- **`pt` backend (schema `version: 1`)** — simplest, zero RDMA/O_DIRECT dependencies, ideal for 200–2,000 English conversations (~2–20 GB on local NVMe):
  - `dataset.json`:
    ```json
    {
      "version": 1,
      "last_hidden_states_prenorm": false,
      "capture": {
        "target_model_path": "...",
        "aux_hidden_states_layers": [1, 9, 17, 25, 33],
        "store_last_hidden_states": true,
        "engine": {"type": "vegajet", "layer_limit": null, "extra_args": {}}
      },
      "id": "<uuid4-hex>"
    }
    ```
  - `manifest.jsonl`: one JSON row per sample:
    `{"split": "train"|"eval", "data_id": "<str>", "file": "samples/<sha1>.pt", "seq_len": <int>, "input_digest": "<32-hex>"}`
  - `samples/<sha1>.pt`: `torch.save` dict (loaded with `weights_only=True, mmap=True`):
    - `input_ids`: `[S]` or `[1, S]` `int64` token IDs
    - `hidden_states`: `[S, num_aux_layers * target_hidden_size]` `bf16` (or `fp16`/`fp32`) concatenated auxiliary target hidden states in `aux_hidden_states_layers` order
    - `last_hidden_states`: `[S, target_hidden_size]` `bf16` target final hidden states (post-norm when `last_hidden_states_prenorm=false`; pre-norm when `true`)
    - `target` (optional): sparse top-k or dense target logits/probs when available
    - `data_id`: `<str>` matching manifest
    - `packed_loss_mask`: `str | None` (run-length encoded loss mask `0,120,1,45,...` or explicit `loss_mask` tensor)
    - `metadata`: `dict` (e.g. `{"language": "en", "domain": "coding|tool|reasoning|prose", "source": "vegajet"}`)
- **`segment` backend (schema `version: 2`)**: packs samples into multi-GB segments with optional SHA-256 checksums (`torchspec/offline/segment_store.py`). Supported directly by `OfflineDataset` without Mooncake.

### Target Head Weights Required During Offline Training
- `embed_tokens` (`model.embed_tokens.weight`): frozen, loaded into draft model for noise/anchor token embeddings.
- `lm_head` (`lm_head.weight`): frozen, loaded via `TargetLMHead` to project draft hidden states (and `last_hidden_states` for L1/KL distillation & confidence head accept-rate regression).
- Final `norm` (`model.norm.weight`): required ONLY when `last_hidden_states_prenorm=true` AND the objective uses `last_hidden_states` (`l1_loss_alpha > 0` or `confidence_head_alpha > 0`).
- **VegaJet Enhancement (`sparse_logits` / `VJLG v1`)**: VegaJet already dumps full-vocab FP32 target logits (`VJLG v1` via `--dump-logits`) and per-layer hidden states (`VJHS` / `ds41-dump-hidden/1` `.npz` via `--dump-hidden`). Our offline trainer supports BOTH:
  1. Standard TorchSpec `last_hidden_states` + frozen `lm_head` (and optional `norm`), AND
  2. Direct sparse top-k / `VJLG` target logits captured straight from VegaJet's quantized/overlay engine (eliminating any residual quantized-head mismatch).

---

## 2. Native Draft Models & VegaJet Fleet Coverage

| VegaJet Engine | Deployed Draft | Native in Upstream TorchSpec? | Deployed Format & Overlay | Integration in `torchspec-vegajet` |
|---|---|---|---|---|
| **DeepSeek-V4.1-Flash** (`vegajet-ds41`) | **DSpark** (3L MLA + MoE 44/128E + Markov + Confidence) | **Yes** (`DSparkDraftModel`, `K3DSparkModel`, `DSparkModel`) | `VEGAJET_DSPARK_DRAFT_OVERLAY` (`core/ds41_dspark_draft_overlay.hpp`): 23-plane safetensors (`F8_E4M3` + `F8_E8M0` 32×32 + `BF16`); pack experts W4/Q2 | Native `K3DSparkModel`/`DSparkDraftModel` + `ds41_dspark_overlay` exporter (strictly validated against `ds41_dspark_draft_overlay.hpp` contract) + `fp8_e4m3_e8m0` / `w4_g32` / `vj_q2_dot8` QAT |
| **Hy4.1 Flash** (`vegajet-hy41`, Unbound overlay) | **DFly2.1** (5L gated-MLA + SwiGLU + `mtp_fusion` + `logit_correction` + `confidence_head`, 91 tensors) | Partial (`DFlash2DraftModel` covers DFlash2; DFly2.1 has Hy4 gated-MLA + `mtp_fusion` + `logit_correction`) | `--draft model-00132-of-00132.safetensors` (BF16) + `--draft-q8 dfly2.1-q8_0.safetensors` (ggml Q8_0: FP16 scale + 32 int8 = 34B/block, `hy41_dfly_q8.py`) | Dedicated `HY4DFly21DraftModel` matching all 91 keys 1:1 + `q8_0` STE QAT + exact byte-compatible `hy41_dfly21_q8` repacker |
| **Qwen4-35B-A3B** (`vegajet-qwen4`) | **DFlash2** & **`blk.40` MTP** (low-concurrency interactive profile, N ≤ 8) | **Yes** (`DFlash2DraftModel`, `DFlash2Model`; MTP was Megatron-only) | Serving safetensors / GGUF `blk.40` | Native `DFlash2DraftModel` + pure-PyTorch `MTPDepthDraftModel` (no Megatron) |
| **Mistral 5 Nano** (`nano-swarm`) | **Depth-3 MTP** *(workspace untouched per owner instruction)* | Megatron-only upstream | Native depth-K MTP heads | Standalone pure-PyTorch `MTPDepthDraftModel` inside `torchspec-vegajet` only; **zero edits** to Nano workspaces |

---

## 3. Upstream Bugs, Cluster Plumbing & ROCm (gfx906) Audit

### Upstream Bugs Checked at HEAD (`0ace5e0`)
1. **#214 (`rope_parameters` `KeyError` under `transformers 5.x`)**: Fixed in `DFlashConfig` and `torchspec/models/ops/rope.py` (`resolve_rope_theta`), verified against `transformers 5.27.1`.
2. **#215 (`DFlash`/`DSpark` ignoring `rope_scaling` during training)**: Fixed in `DFlashAttention` (`build_rotary_embedding`), **HOWEVER** `DFlash2Config.__init__` (lines 216–226) still explicitly rejects `rope_scaling` / non-default `rope_parameters` when `attention_mode == "gqa"`. **Patched in fork** so GQA DFlash2 supports `yarn`/`linear`/`dynamic`/`llama3` RoPE scaling on long English coding/reasoning traces.

### Cluster / CUDA Plumbing Stripped or Made Optional
- `pyproject.toml` / `setup.py`: `setuptools-rust` (`torchspec_smg`), `mooncake-transfer-engine`, `ray`, `vllm`, `sglang`, `tensorrt-llm`, `flash-attn-4`, `wandb`, `openai-harmony`, `qwen-vl-utils` moved to optional extras. Default `dataset.rendering_backend=huggingface`.
- `torchspec.train_entry` requires Ray + Mooncake + FSDP even for single-GPU `offline` mode. Our `torchspec.vegajet` single-GPU offline trainer runs directly on TorchSpec's `OfflineDataset`, `DFlashModel`, `DFlash2Model`, `DSparkModel`, `HY4DFly21Model`, and `MTPDepthModel` with **zero Ray, zero Mooncake, zero FSDP**, and works identically on one MI50 (ROCm 6.3) or a rented single CUDA GPU.

### ROCm 6.3 / MI50 (gfx906) Specific Patches Required
1. **FlexAttention (`torchspec/models/ops/flex_attention.py`)**: `torch.nn.attention.flex_attention` compiles Triton kernels that fail or degrade on gfx906. We add an exact **chunked PyTorch SDPA block-causal attention backend** (`TORCHSPEC_ATTENTION_BACKEND=sdpa`, auto-enabled on ROCm `torch.version.hip is not None`) that computes the exact `_create_dflash_mask_mod` mask (context `kv < anchor_pos`, intra-block `is_causal`, `sliding_window`, `block_keep_mask`) in bounded memory (`chunk_blocks=32`) with full autograd backward support.
2. **MoE `F.grouped_mm` (`torchspec/models/draft/moe.py`)**: `F.grouped_mm` is not supported on gfx906 ROCm 6.3. We add an exact per-expert fallback in `ExpertBank.forward` when `F.grouped_mm` is unsupported or `TORCHSPEC_MOE_FALLBACK=1`.
3. **Optimizer (`torchspec/training/optimizer.py`)**:
   - Auto-fallback from `AdamW(..., fused=True)` to standard `AdamW(..., fused=False)` when fused kernels are unavailable on gfx906, preserving finite-grad guard.
   - Add **MoE `expert_lr_multiplier`** (default `10.0` for MoE drafts; warns/guards against divergent `>= 20.0`) and **`freeze_router`** support, feeding per-group `max_lr`/`min_lr` into `LRSchedulerWithWarmup`.
4. **QAT (`torchspec/vegajet/qat.py`)**: Upstream has `mx.py` codec (`mxfp4`, `mxfp8`, `deepseek_fp8`), but no STE QAT forward hooks. We add full STE QAT supporting `q8_0`, `fp8_e4m3_e8m0`, `mxfp8`, `mxfp4`, `w4_g32`, and `vj_q2_dot8`.

---

## 4. TorchSpec v2 Proven Presets Baked In (`torchspec/vegajet/presets.py`)

Directly encoded from LightSeek's TorchSpec v2 ablations (skipping hyperparameter rediscovery):
- **Denser anchors + more epochs**: `num_anchors=512`, `epochs=4..10` (replay dumps hidden states once and reuses them every epoch).
- **LR schedule**: `decay_style="linear"`, warmup `0.05..0.10`, optional continual-training pass (`load_path` with 0.25×–0.3× LR on fresh English chats).
- **MoE draft recipe (DSpark)**: Start from dense/existing weights + QAT matching target quant (`fp8_e4m3_e8m0` / `w4_g32` / `vj_q2_dot8`), `expert_lr_multiplier=10.0` (never `20x`/`30x`), `4 epochs`, linear LR decay.
- **Hy4.1 DFly2.1 recipe**: `q8_0` QAT matching `dfly2.1-q8_0.safetensors`, `512 anchors`, `4–10 epochs`, linear LR decay, trained on hidden states captured from Hy4.1 Unbound on English coding/tool/reasoning/prose chats.
- **English-only**: All bundled benchmark corpora, loss-masking defaults, and A/B gates are strictly English (coding, agentic tool traces, long reasoning, general prose).
