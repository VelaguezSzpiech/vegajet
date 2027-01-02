# TorchSpec-VegaJet (`torchspec-vj` / `vj spec`)

ROCm 6.3 / AMD MI50 (`gfx906`) fork of [`lightseekorg/TorchSpec`](https://github.com/lightseekorg/TorchSpec) (v2, commit `0ace5e0`) adapted for **universal offline capture-and-replay speculative draft fine-tuning** across all VegaJet engines on **English workloads** (coding, agentic tool traces, long reasoning, technical prose) with **zero target-quality loss**.

## What Changed vs. Upstream TorchSpec

- **Zero cluster/CUDA bloat**: `ray`, `mooncake`, `vllm`, `sglang`, `tensorrt-llm`, `flash-attn-4`, `wandb`, `numba`, and the Rust tokenizer (`setuptools-rust`) are optional. Installs cleanly into `/srv/dev/opt/venvs/rocm-kl-lora`.
- **ROCm 6.3 `gfx906` native execution**:
  - Exact chunked PyTorch SDPA block-causal attention (`SDPADFlashBlockMask`, auto-selected on ROCm) matching FlexAttention `_create_dflash_mask_mod` bit-for-bit with bounded VRAM and zero NaN backward gradients on invalid blocks.
  - Exact per-expert fallback in `ExpertBank` when `F.grouped_mm` is unsupported on `gfx906`.
  - Unfused AdamW fallback in `BF16Optimizer` with finite-grad skip, **10× MoE Expert LR** param-group scaling (guarding against divergent `≥20×`), and optional **frozen router**.
  - Automatic `bfloat16 -> float16` fallback on ROCm `gfx906` (MI50 lacks native BF16 rocBLAS GEMM); **live MI50 Card-0 smoke test (`scripts/mi50_smoke_test.py`) PASSED** for both `dspark_moe_fp8_w4_qat` (`1.21 steps/s`, `1.80 GiB` VRAM) and `dflash2_yarn_q8_qat` (`3.88 steps/s`, `1.26 GiB` VRAM) with 0 NaNs.
  - Upstream `#214` (`rope_parameters` on `transformers 5.x`) and `#215` (GQA `DFlash2` `rope_scaling` / YaRN) fixed and tested.
- **Exact VegaJet STE QAT** (`torchspec/vegajet/qat.py`): `q8_0` (bit-exact with `hy41_dfly_q8.py`), `fp8_e4m3_e8m0` (DeepSeek 32×32 E8M0 via `mx.py`), `mxfp8`, `mxfp4`, `w4_g32`, and `vj_q2_dot8`.
- **Full VegaJet Fleet Adapters**:
  - `hy41`: `HY4DFly21DraftModel` (exact 91-key PyTorch twin of `model-00132-of-00132.safetensors`) + bit-exact `hy41_dfly21_q8` repacker (`--draft-q8`).
  - `ds41`: Native `DSparkDraftModel` / `K3DSparkModel` + verified 23-plane `VEGAJET_DSPARK_DRAFT_OVERLAY` repacker (`F8_E4M3` + `F8_E8M0` + `BF16`).
  - `qwen4`: Native `DFlash2DraftModel` + pure-PyTorch `MTPDepthDraftModel` (interactive `N ≤ 8` profile).
  - `nano`: Standalone pure-PyTorch `MTPDepthDraftModel` (`read_only_workspace: true` — live Nano workspace is never modified).
- **Single-GPU offline trainer + optional cloud burst**: Runs on one MI50 (`gpuq run --cards any`, `< 24 GiB` VRAM, target backbone never loaded) or exports a 100% standard PyTorch tarball (`torchspec-vj bundle --export`) for a 15-minute rented GPU run.

## Quickstart

```bash
# List fleet engines and baked-in TorchSpec v2 presets
vj spec fleet

# CPU-only preflight before reserving any GPU
vj spec preflight --engine hy41 --data /srv/dev-bulk/datasets/torchspec/hy41-en

# Convert VegaJet hidden/logit dumps (VJHS / ds41-dump-hidden .npz / VJLG v1)
vj spec capture --engine ds41 --npz /path/to/*.npz --out /srv/dev-bulk/datasets/torchspec/ds41-en

# Run single-card MI50 offline QAT training through gpuq
vj spec train --engine hy41 --data /srv/dev-bulk/datasets/torchspec/hy41-en \
  --out /srv/dev-bulk/builds/torchspec-vegajet/hy41-r1 --gpuq

# Repack and verify byte contract
vj spec repack --format hy41_dfly21_q8 \
  --src /srv/dev-bulk/builds/torchspec-vegajet/hy41-r1/final/model.safetensors \
  --dst /srv/dev-bulk/builds/torchspec-vegajet/hy41-r1/dfly2.1-q8_0.safetensors --verify

# Paired base -> cand -> base English held-out A/B gate (0 token diff required)
vj spec eval --mode offline --algorithm dfly21 \
  --base /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors \
  --cand /srv/dev-bulk/builds/torchspec-vegajet/hy41-r1/final \
  --data /srv/dev-bulk/datasets/torchspec/hy41-en

# Full autonomous cycle with DRAFT-TRIALS.tsv ledger
vj spec loop --engine hy41 --data /srv/dev-bulk/datasets/torchspec/hy41-en \
  --out /srv/dev-bulk/builds/torchspec-vegajet/runs/hy41
```

## Documentation Index

- [AUDIT.md](AUDIT.md) — Upstream audit, offline schema, ROCm/MI50 patches, and presets.
- [docs/VEGAJET_CAPTURE_CONTRACT.md](docs/VEGAJET_CAPTURE_CONTRACT.md) — Binary dump & repack contracts (`VJHS`, `ds41-dump-hidden/1`, `VJLG v1`, `hy41_dfly21_q8`, `ds41_dspark_overlay`).
- [skills/vegajet-draft-loop/SKILL.md](skills/vegajet-draft-loop/SKILL.md) — Repo-local autonomous loop skill.
- Global workstation skill: `$HOME/.agents/skills/torchspec-vegajet/SKILL.md`.
