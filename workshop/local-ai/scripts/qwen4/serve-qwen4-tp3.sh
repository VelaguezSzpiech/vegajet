#!/bin/bash
# Mode A — Qwen4-35B-A3B UD-Q8_K_XL on all 3 MI50s, one OpenAI-compatible endpoint, continuous batching,
# full 1M context (q8_0 KV), built-in MTP head, PLE (n-gram embedding) table read on demand from disk.
# Run inside a gpuq window (whole rig). Env overrides: PORT CTX NP SPEC(mtp|none) DRAFT_N HOST EXTRA.
set -euo pipefail
LLAMA=${LLAMA:-$HOME/src/llama.cpp-qwen4/build/bin/llama-server}
M=${M:-/srv/ai/models/qwen/qwen4-35b-a3b/unsloth/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf}
MMPROJ=${MMPROJ:-/srv/ai/models/qwen/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf}
PORT=${PORT:-8091} HOST=${HOST:-127.0.0.1} CTX=${CTX:-1048576} NP=${NP:-4} SPEC=${SPEC:-mtp} DRAFT_N=${DRAFT_N:-2}   # K=2: +15% at B=1 (measured); K=3 gave +2%
unset HIP_VISIBLE_DEVICES   # gpuq exports ROCR+HIP filters; HIP applies both (see vegajet-rig-run skill)
# ROCm 6.4.1 rocBLAS ships no gfx906 Tensile kernels (batched GEMM aborts: "Cannot read TensileLibrary.dat ...
# gfx906"); use the ROCm 6.3 gfx906 Tensile library (toolchains dir per /etc/workstation/STORAGE.md).
export ROCBLAS_TENSILE_LIBPATH=${ROCBLAS_TENSILE_LIBPATH:-/srv/dev/opt/rocblas-gfx906-tensile-6.3}
args=(-m "$M" --host "$HOST" --port "$PORT" -ngl 999 -sm layer -dev "${DEV:-ROCm0,ROCm1,ROCm2}"
      -c "$CTX" -np "$NP" --kv-unified -cb -fa on -ctk q8_0 -ctv q8_0
      --lazy-mode auto --jinja --metrics --slots --cache-reuse 256 -a qwen4-35b-a3b)
# Above 256K context the default 512-token ubatch makes llama.cpp copy a ~1 GB host-side attention mask per step;
# on ROCm 6.4 that livelocks in amdgpu_amdkfd_restore_userptr_worker (measured 2026-12-04: 1M ctx hangs at
# warmup with ub 512, runs at 45.9 tok/s with ub 128). Override with UB=.
UB=${UB:-$([[ $CTX -gt 262144 ]] && echo 128 || echo 512)}
args+=(-ub "$UB" -b 512)
[[ -n $MMPROJ && -f $MMPROJ ]] && args+=(--mmproj "$MMPROJ")
[[ $SPEC == mtp ]] && args+=(--spec-type draft-mtp --spec-draft-n-max "$DRAFT_N")
# shellcheck disable=SC2086
exec "$LLAMA" "${args[@]}" ${EXTRA:-}
