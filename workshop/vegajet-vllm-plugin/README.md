# vegajet-vllm-plugin

Installable `vllm.general_plugins` wheel and reproducible launcher for serving **Qwen4-35B-A3B** (`UD-Q4_K_XL` GGUF, TP=2) on pinned `ttdxq/gfx906-vllm` (`2d34adc8ce420b048cbcdfc8bc2de731ec45cdf0`) with optimized VegaJet in-place K-quant (`Q4_K`/`Q5_K`/`Q6_K`) `gfx906` routed-MoE kernels.

## Architecture & Optimizations

- **Plugin entry point**: `vllm.general_plugins` -> `vegajet = vegajet_vllm_plugin:register` (idempotent per worker, version- and signature-checked local wrapper retaining the pristine stock callable; zero persistent `site-packages` edits).
- **Optimized in-place K-quant kernels (`gfx906` HSACO)**: Derived from VegaJet donor `2446c10989b61205bc43c609a11c6b3b9a5a22f5` (`ops/kernels/vj_qwen4exp.hip`), covering 100% of Qwen4-35B-A3B's 41 routed-MoE layers (24× Q4_K / 17× Q5_K gate+up; 24× Q6_K / 17× Q5_K down) with zero weight repacking overhead:
  - Precomputed Q8 half-sums (`sum0`, `sum1`) packed with FP16-rounded scale `d` into `uint2` (halving `v_dot4_i32_i8` count across Q4_K, Q5_K, and Q6_K).
  - Aligned 128-bit `uint4` loads for Q4_K/Q5_K and 16-bit loads for Q6_K.
  - Sub-warp `G=32` mapping for W13 (`D=2048`) and `G=8` for W2 (`inter=256`), passing all VegaJet code-object gates (`36–39 VGPRs <= 48`, `0` spills, `0` private memory, `0` LDS-direct).
  - Cached HSACO integrity verification after first load + default `VEGAJET_MAX_TOKENS=16`.
- **Safety & fallback**: `VEGAJET_OP=0` executes pristine stock behavior; `VEGAJET_OP=1` validates CUDA device, shapes, dtypes (`uint8` weights, `int32` IDs, `float32` weights, `F32/F16/BF16` activations), contiguity, quant types, offload flags, and HIP graph capture readiness before enqueue, falls back cleanly to stock on unsupported inputs without disabling subsequent acceleration, and latches fail-closed on any GPU launch error.

## Supported Models, Formats & Limitations

- **Supported model / quant formats**: Qwen4-35B-A3B GGUF routed MoE (`SiLU` activation, `D % 256 == 0`, `inter % 256 == 0`, `M <= VEGAJET_MAX_TOKENS` [default 16], GGML `Q4_K=12`, `Q5_K=13`, `Q6_K=14`, resident GPU weights). Larger prefill batches (`M > 16`), offloaded experts, or other quant types fall back automatically to stock `gfx906-vllm`.
- **Numerical parity**: Operator-level `rel_l2 = 4.5e-4–6.3e-4` vs stock `_fused_moe_gguf` (`96.1%–97.8%` within `<= 1` FP16 ULP on Q5_K+Q5_K / Q4_K+Q5_K, `79.5%–84.5%` on Q4_K+Q6_K); 100% deterministic repeatability (`stock vs stock = 6/6`, `plugin vs plugin = 6/6`). On the 6-prompt greedy corpus, 4/6 prompts match stock token-for-token; the 2 divergences occur at near-50/50 top-2 logit ties (`0.03125` and `0.0625` margin) consistent with FP16 numerical variation.
- **Workstation / driver limitations**:
  - Host kernel runs with `amdgpu.cwsr_enable=0` and default `RLIMIT_MEMLOCK` (preventing `mlock2` of pinned host buffers). Under sustained multi-hundred-token prefills, Linux MMU-notifier reclaim/compaction can trigger `amdgpu` KFD queue preemption resets (`Queue preemption failed`) in both stock (`VEGAJET_OP=0`) and plugin (`VEGAJET_OP=1`) modes.
  - At `M=1` single-stream decode, routed MoE is ~12.6% of total Qwen4-35B-A3B step time (Amdahl ceiling); larger end-to-end gains appear under concurrent multi-stream decode (`M=4`), where the MoE operator is `1.62×–1.95×` faster than stock.

## One-Command Operations

```bash
# 1. Fresh isolated install into a private Python 3.11 uv venv (verifies all 6 asset SHA256 digests + ROCm 10.2 ABI)
./install.sh --venv-dir /srv/dev-bulk/builds/<run>/venv --assets-dir /srv/dev-bulk/builds/<run>/assets

# 2. Offline preflight (zero GPU access; verifies plugin, shards, ROCm 10.2 ABI, guards, clearance expiry)
./serve-vegajet-vllm.sh --check

# 3. Start supervised TP=2 loopback server (stock mode)
VEGAJET_OP=0 ./serve-vegajet-vllm.sh start

# 4. Start supervised TP=2 loopback server (VegaJet enabled)
VEGAJET_OP=1 ./serve-vegajet-vllm.sh start

# 5. Health check and chat smoke
./serve-vegajet-vllm.sh health
./serve-vegajet-vllm.sh smoke

# 6. One-command rollback to stock (stops enabled server and restarts VEGAJET_OP=0)
./serve-vegajet-vllm.sh rollback

# 7. Cooperative stop and port drain
./serve-vegajet-vllm.sh stop

# 8. Clean uninstall of owned private runtime
./install.sh --uninstall --venv-dir /srv/dev-bulk/builds/<run>/venv
```

## Hardware, ABI & GPUQ Prerequisites

- **ROCm 10.2** userspace (`libamdhip64.so.7`, `librocblas.so.5`, `libamd_smi.so.27`, `librocsolver.so.0`, and `gfx906` Tensile files) plus `GLIBC_2.43`-capable Python 3.11 interpreter (supplied privately on Ubuntu 24.04 hosts via `--python-bin` without modifying host libraries).
- **Canonical GPUQ service**: `/usr/local/bin/gpuq` release `2026.12.13.2` (SHA-256 `cb78b53e8254bdd1f576d1f0475e99b53b2d8005ff8b35de85db654e9dd92466`), active `gpuq`, `gpuq-safety`, `mi50-guard`, and `mi50-vrmem1-watch` services, explicit owner clearance, `200 W` caps, `75°C` HBM hard stop, and `0 UE/DE` RAS errors.
