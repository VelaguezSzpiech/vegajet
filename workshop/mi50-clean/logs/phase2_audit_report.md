# Phase 2 Audit & Verification Report — Dynamic 2-to-3 AMD MI50 (gfx906) Blueprint

**Date:** 2026-11-21 (UTC)  
**Toolchain:** Rootless TheRock 7.12 (`$HOME/therock-7.12` -> `$MNT/coding/opt/therock-7.12`, Clang 22.0.0, `AMDGPU_TARGETS=gfx906`, `GGML_HIP_NO_VMM=1`)  
**Hardware State:** `2× AMD Instinct MI50 32GB` (`card1`/`card2`, VBIOS `113-D1631711-100`, parity `OK`, power cap `150.0W` enforced, usable VRAM `62.5 GiB`, `$MNT/coding` `54 GiB` free)  
**GPU Handoff State:** **FREE** (`ornith-server.service` and `strata-flash-next.service` stopped; `rocm-smi --showpids` confirms 0 active KFD PIDs).

---

## 1. Unified Launcher Audit & Fixes (`/usr/local/bin/mi50-launch.sh`)

Source: `$MNT/coding/projects/mi50-blueprint/system/mi50-launch.sh` (installed to `/usr/local/bin/mi50-launch.sh`, mode `0755`).  
Full dry-run matrix & negative guardrail log: `logs/phase2_launcher_audit.log`.

| Guardrail / Feature | Status | Verified Behavior |
|---|---|---|
| `vllm` N=3 head-indivisible / unknown -> `PP=3` | **PASS** | `--heads 32 --kv-heads 8` and unknown heads both emit `--pipeline-parallel-size 3 --tensor-parallel-size 1` with `HIP_VISIBLE_DEVICES=0,1,2` (utilizing all 3 GPUs). |
| `vllm` N=3 head-divisible -> `TP=3` | **PASS** | `--heads 24 --kv-heads 6` emits `--tensor-parallel-size 3` with `HIP_VISIBLE_DEVICES=0,1,2`. |
| `vllm` numeric Docker GIDs | **PASS** | Explicitly resolves & validates numeric `--group-add 44 --group-add 992` (`video=44`, `render=992`). |
| `rb4` strict `TP=2` pin at `N=3` | **PASS** | Keeps `HIP_VISIBLE_DEVICES=0,1`, `--tensor-split 1,1`, `TP=2`, and `62.5 GiB` VRAM ceiling even under `--simulate-n 3`. |
| Explicit VRAM ceiling enforcement | **PASS** | Enforces `62.5 GiB` (`N=2` & `rb4`) / `93.8 GiB` (`N=3`). Verified: 68 GiB test GGUF **refused (exit 43)** on `ornith` at `N=2` and on `rb4` at `N=3`, **allowed** on `ornith` at `N=3`. Hybrid streaming profiles (`strata`, `hy4-flash`) emit ceiling advisory instead of refusing. |
| `hy4-flash` / Engram `--no-mlock` guard | **PASS** | `--no-mlock` enforced in launch command; passing `--mlock` in extra args is **refused (exit 44)** to prevent pinning 59.05 GiB FP8 Engram into 64 GiB DDR4. |
| All 8 profiles dry-run (`N=2` & `--simulate-n 3`) | **PASS** | `ornith`, `qwen38`, `hy4-flash`, `rb4`, `gyro-l`, `turbo3`, `strata`, `vllm` all pass cleanly with TheRock 7.12 `LD_LIBRARY_PATH`. |

---

## 2. Tier 1 Engine Builds (Wave 1 Fixes + Wave 2 Builds)

Root cause fixed in Wave 1 (`mx-llama-ruquant`, `llama-qwen4exp-mtp`) and applied preemptively to `llama-gyro-l`: upstream `scripts/ui-assets.cmake` failed validating Hugging Face `latest/dist.tar.gz` against old `bundle[hash].js` asset names. Reconfiguring with `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF` (and clearing stale `build/tools/ui/dist`) cleanly disabled embedded Web UI download and completed linking with zero compiler errors.

| Engine | Repo / Path | Wave | Targets Built | Smoke / Device Enum |
|---|---|---|---|---|
| `mx-llama-ruquant` | `engines/mx-llama-ruquant` | Wave 1 (fixed) | `llama-cli`, `llama-server`, `llama-bench`, `test-backend-ops` | **PASS** (2× `gfx906`, 32752 MiB each) |
| `llama-qwen4exp-mtp` | `engines/llama-qwen4exp-mtp` | Wave 1 (fixed) | `llama-cli`, `llama-server`, `llama-bench`, `test-backend-ops` | **PASS** (2× `gfx906`, 32752 MiB each) |
| `llama-hy-v4-flash` | `engines/llama-hy-v4-flash` | Wave 1 | `llama-cli`, `llama-server`, `llama-bench`, `test-backend-ops` | **PASS** (2× `gfx906`, 32752 MiB each) |
| `llama-gyro-l` | `engines/llama-gyro-l` | Wave 2 | `llama-cli`, `llama-server`, `llama-bench` | **PASS** (`0.5.0-dev dc255f2`, 2× `gfx906`) |
| `llama-turbo3` | `engines/llama-turbo3/llama-cpp-gfx906-turbo` | Wave 2 | `llama-cli`, `llama-server`, `llama-bench` | **PASS** (`c9790f9`, 2× `gfx906`, gfx906 fused/q8 kernels) |
| `strata` | `engines/strata/engine` (`-DSTRATA_HIP_GFX906=ON`) | Wave 2 | `build/strata` (`28 MiB`) | **PASS** (`strata 0.1.63`, `--help`/`--version` OK) |
| `vllm-gfx906` | `unverbraucht/vllm-gfx906:0.28.0-4b7e0b7eb2` | Container | Docker image (`--group-add 44 --group-add 992`) | **PASS** (`vllm 0.28.0`, `torch 2.13.0+gfx906`, `hip 7.14.60850`, 2 GPUs) |

---

## 3. Exclusive GPU Kernel Correctness Verification

1. **`mx-llama-ruquant` W4A4 / RB4 (`test-backend-ops -o MUL_MAT -p type_a=w4a4`)** — `logs/phase2_w4a4_verify.log`:
   - `HIP_VISIBLE_DEVICES=0`: **`80/80` supported tests passed** (`w4a4` + `w4a4h`, `Backend ROCm0: OK`, `2/2 backends passed`; unsupported `m=136` shapes cleanly skipped).
   - `HIP_VISIBLE_DEVICES=1`: **`80/80` supported tests passed** (`w4a4` + `w4a4h`, `Backend ROCm0: OK`, `2/2 backends passed`).
2. **`GGML_OP_SOLVE_TRI` CPU Fallback + HIP Graph Capture Guard (`test-backend-ops -o SOLVE_TRI`)** — `logs/phase2_solve_tri_verify.log`:
   - Verified both `solve_tri.cu` (`GGML_CUDA_CC_IS_GCN` CPU fallback) and `ggml-cuda.cu` (`node->op == GGML_OP_SOLVE_TRI` graph guard) are applied in both repos.
   - `llama-qwen4exp-mtp` (`HIP_VISIBLE_DEVICES=0`): **`24/24` tests passed** (`Backend ROCm0: OK`, `2/2 backends passed`).
   - `llama-hy-v4-flash` (`HIP_VISIBLE_DEVICES=0`): **`26/26` tests passed** (`Backend ROCm0: OK`, `2/2 backends passed`).

---

## 4. `2× MI50` `pp2048` & `tg128` Baseline Benchmarks

Config: `HIP_VISIBLE_DEVICES=0,1`, `GGML_HIP_NO_VMM=1`, `-ngl 999 -sm layer -ts 1/1 -fa on -p 2048 -n 128 -r 3`.  
Structured JSON: `benchmarks/tier1_2x_baseline.json` | Raw log: `logs/phase2_benchmarks_raw.log`.

| Engine | Model | Size (GiB) | KV Cache | `pp2048` (tok/s) | `tg128` (tok/s) | Peak `TMem` (°C) | Peak `TJunc` (°C) | Status |
|---|---|---:|---|---:|---:|---:|---:|---|
| `llama-hy-v4-flash` | `Ornith-122B-AD-D4` | 42.07 | `f16` | **563.37 ± 4.21** | **40.28 ± 0.06** | 47.0 | 60.0 | **OK** |
| `mx-llama-ruquant` | `Ornith-122B-AD-D4` | 42.07 | `f16` | **447.14 ± 0.62** | **41.35 ± 0.12** | 46.0 | 60.0 | **OK** |
| `llama-gyro-l` | `Ornith-122B-AD-D4` | 42.07 | `f16` | **415.98 ± 1.61** | **39.66 ± 0.24** | 51.0 | 65.0 | **OK** |
| `llama-qwen4exp-mtp` | `Ornith-122B-AD-D4` | 42.07 | `f16` | **370.10 ± 10.69** | **29.88 ± 0.10** | 54.0 | 66.0 | **OK** |
| `mx-llama-ruquant` | `Qwen3.8-27B-UD-Q4_K_XL` | 16.35 | `f16` | **364.00 ± 0.75** | **27.44 ± 0.05** | 55.0 | 63.0 | **OK** |
| `llama-hy-v4-flash` | `Qwen3.8-27B-UD-Q4_K_XL` | 16.35 | `f16` | **361.46 ± 0.35** | **25.20 ± 0.01** | 57.0 | 65.0 | **OK** |
| `llama-qwen4exp-mtp` | `Qwen3.8-27B-UD-Q4_K_XL` | 16.35 | `f16` | **327.14 ± 0.90** | **23.98 ± 0.04** | 59.0 | 68.0 | **OK** |
| `llama-gyro-l` | `Qwen3.8-27B-UD-Q4_K_XL` | 16.35 | `f16` | **326.22 ± 0.88** | **23.93 ± 0.05** | 59.0 | 68.0 | **OK** |
| `llama-turbo3` | `Qwen3.8-27B-UD-Q4_K_XL` | 16.35 | `turbo3` | — | — | — | — | Unsupported (`missing tensor 'blk.64.ssm_conv1d.weight'`; pre-MTP ggml 0.9.8) |
| `llama-turbo3` | `Ornith-122B-AD-D4` | 42.07 | `turbo3` | — | — | — | — | Unsupported (`missing tensor 'blk.48.ssm_conv1d.weight'`; pre-MTP ggml 0.9.8) |
| `mx-llama-ruquant` / `llama-turbo3` | `flint-Q8_0` | 39.40 | `f16` / `turbo3` | — | — | — | — | Unsupported (`unknown model architecture: 'flint'`) |

### Thermal, Power & ECC Safety Summary
- **Peak HBM2 `TMem`:** **59.0 °C** (`card1`: 55.0 °C, `card2`: 59.0 °C) — strictly below the `70.0 °C` ceiling.
- **Peak `TJunction`:** **68.0 °C** (`card1`: 68.0 °C, `card2`: 68.0 °C).
- **Power Cap:** `150.0 W` strictly enforced on both GPUs (`rocm-smi --showmaxpower` & `hwmon/power1_cap=150000000`; Vega20 instantaneous `power1_input` bursts peaked at 210–213 W under SMU averaging).
- **ECC / RAS Integrity:** **0 correctable, 0 uncorrectable, 0 deferred errors** across `UMC`, `GFX`, `SDMA`, `MMHUB`, `PCIE_BIF`, and `HDP` on both GPUs before and after the full benchmark suite (`rocm-smi --showrasinfo all` + sysfs `umc_err_count`).
- **Disk Headroom:** `$MNT/coding` has **54 GiB free** (`77%` used; well above the 20 GiB threshold).
