#!/usr/bin/env bash
# Clean-Slate Dynamic 2-to-3 AMD MI50 (gfx906) Tier 1 Unified Launcher
# Self-contained inside $MNT/coding/projects/mi50-clean/ (zero legacy paths).
# Reads /run/mi50/topology.env and scales across N in {2, 3} with zero recompilation.
set -euo pipefail

TOPO_ENV="${MI50_TOPO_ENV:-/run/mi50/topology.env}"
CLEAN_DIR="${MI50_CLEAN_DIR:-$MNT/coding/projects/mi50-clean}"
THEROCK_DIR="${THEROCK_DIR:-$MNT/coding/opt/therock-7.12}"
MODELS_DIR="${MI50_MODELS_DIR:-/models}"
VLLM_IMAGE="${MI50_VLLM_IMAGE:-unverbraucht/vllm-gfx906:0.28.0-4b7e0b7eb2}"

DRY_RUN=0
SIMULATE_N=""
PROFILE=""
MODEL_OVERRIDE=""
PORT="8080"
HOST="127.0.0.1"
CTX_OVERRIDE=""
ATTN_HEADS=""
KV_HEADS=""
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: mi50-launch.sh <profile> [options] [-- <extra engine args>]

Profiles:
  ornith         Ornith-1.5-122B (auto-promotes quant/ctx at N=3)
  qwen38         Qwen3.8-27B / Qwen3.8-Flash-Next (qwen4exp/mtp + SOLVE_TRI CPU fallback)
  hy4-flash      Tencent HY4-Flash (PR #32517 + SOLVE_TRI CPU fallback + Engram --no-mlock guard)
  rb4            mx-llama.cpp ruquant W4A4/RB4 (strictly pinned to TP=2 even when N=3)
  gyro-l         agentionai/llama.cpp TQ3_0 Gyro-L engine
  turbo3         arte-fact/llamacpp-gfx-906-turbo long-context turbo3 KV engine
  strata         Niko1221/Strata hybrid VRAM/RAM/SSD MoE streaming engine
  vllm           unverbraucht/vllm-gfx906 Docker server (PP=3 at N=3 if heads indivisible by 3)
EOF
}

[[ $# -ge 1 ]] || { usage; exit 2; }
if [[ "$1" == "-h" || "$1" == "--help" ]]; then usage; exit 0; fi
PROFILE="$1"; shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_OVERRIDE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --ctx) CTX_OVERRIDE="$2"; shift 2 ;;
    --heads) ATTN_HEADS="$2"; shift 2 ;;
    --kv-heads) KV_HEADS="$2"; shift 2 ;;
    --simulate-n) SIMULATE_N="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

[[ -r "$TOPO_ENV" ]] || { echo "[mi50-launch] FATAL: ${TOPO_ENV} not found." >&2; exit 1; }
# shellcheck disable=SC1090
source "$TOPO_ENV"
[[ "${MI50_VBIOS_PARITY:-UNKNOWN}" == "OK" ]] || { echo "[mi50-launch] FATAL: VBIOS parity != OK." >&2; exit 42; }

N="${SIMULATE_N:-$MI50_COUNT}"
case "$N" in
  2) USABLE_VRAM_GIB="62.5"; ALL_HIP_DEVS="0,1"; ALL_SPLIT="1,1" ;;
  3) USABLE_VRAM_GIB="93.8"; ALL_HIP_DEVS="0,1,2"; ALL_SPLIT="1,1,1" ;;
  *)
    USABLE_VRAM_GIB="$(awk -v n="$N" 'BEGIN {printf "%.1f", n * 31.25}')"
    ALL_HIP_DEVS="$(seq -s, 0 $((N - 1)))"
    ALL_SPLIT="$(python3 -c "print(','.join(['1']*int($N)))")"
    ;;
esac

RUNTIME_LD="${THEROCK_DIR}/lib:${THEROCK_DIR}/lib64:${LD_LIBRARY_PATH:-}"

pick_model() {
  for cand in "$@"; do [[ -e "$cand" ]] && { echo "$cand"; return 0; }; done
  echo "$1"
}

check_vram_ceiling() {
  local mpath="$1" limit_gib="$2"
  [[ -f "$mpath" ]] || return 0
  local sz_bytes sz_gib
  sz_bytes="$(stat -c %s "$mpath")"
  sz_gib="$(awk -v b="$sz_bytes" 'BEGIN {printf "%.2f", b / 1073741824.0}')"
  if awk -v s="$sz_gib" -v l="$limit_gib" 'BEGIN {exit !(s > l)}'; then
    echo "[mi50-launch] FATAL: Model ${mpath} (${sz_gib} GiB) exceeds usable VRAM ceiling (${limit_gib} GiB) — gfx906 has no VMM!" >&2
    exit 43
  fi
}

HIP_DEVS="$ALL_HIP_DEVS"
TENSOR_SPLIT="$ALL_SPLIT"
TP_SIZE="$N"
PP_SIZE=1
CEILING_GIB="$USABLE_VRAM_GIB"
CMD=()
NOTES=()

case "$PROFILE" in
  rb4)
    HIP_DEVS="0,1"; TENSOR_SPLIT="1,1"; TP_SIZE=2; CEILING_GIB="62.5"
    [[ "$N" -ge 3 ]] && NOTES+=("rb4 TP=2 pin enforced: HIP_VISIBLE_DEVICES=0,1 (62.5 GiB ceiling)")
    MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")}"
    check_vram_ceiling "$MODEL" "$CEILING_GIB"
    CTX="${CTX_OVERRIDE:-65536}"
    CMD=("${CLEAN_DIR}/engines/mx-llama-ruquant/bin/llama-server" -m "$MODEL" -ngl 999 -sm tensor --tensor-split "$TENSOR_SPLIT" -fa on -c "$CTX" --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;
  ornith)
    if [[ "$N" -ge 3 ]]; then
      MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/ornith122b-q4/Ornith-122B-UD-Q4_K_XL.gguf" "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
      CTX="${CTX_OVERRIDE:-262144}"
    else
      MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
      CTX="${CTX_OVERRIDE:-131072}"
    fi
    check_vram_ceiling "$MODEL" "$CEILING_GIB"
    CMD=("${CLEAN_DIR}/engines/mx-llama-ruquant/bin/llama-server" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -ctk f16 -ctv f16 -c "$CTX" --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;
  qwen38)
    MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")}"
    check_vram_ceiling "$MODEL" "$CEILING_GIB"
    CTX="${CTX_OVERRIDE:-$(( N >= 3 ? 131072 : 65536 ))}"
    CMD=("${CLEAN_DIR}/engines/llama-qwen4exp-mtp/bin/llama-server" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -c "$CTX" --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;
  hy4-flash)
    for arg in "${EXTRA_ARGS[@]}"; do
      [[ "$arg" == "--mlock" ]] && { echo "[mi50-launch] FATAL: --mlock forbidden on hy4-flash (Engram must stay NVMe-mmap'd)!" >&2; exit 44; }
    done
    MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/hy4-flash/Hy4-flash-Q4_K_M.gguf" "${MODELS_DIR}/hy4-flash/Hy4-flash-IQ3_XS.gguf")}"
    check_vram_ceiling "$MODEL" "$CEILING_GIB"
    CTX="${CTX_OVERRIDE:-$(( N >= 3 ? 131072 : 65536 ))}"
    NOTES+=("Engram NVMe-mmap guard active (mlock disabled by default; --mlock explicitly blocked)")
    CMD=("${CLEAN_DIR}/engines/llama-hy-v4-flash/bin/llama-server" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -c "$CTX" --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;
  gyro-l)
    MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/gyro-l/model-TQ3_0.gguf" "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
    check_vram_ceiling "$MODEL" "$CEILING_GIB"
    CTX="${CTX_OVERRIDE:-65536}"
    CMD=("${CLEAN_DIR}/engines/llama-gyro-l/bin/llama-server" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -c "$CTX" --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;
  turbo3)
    MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")}"
    check_vram_ceiling "$MODEL" "$CEILING_GIB"
    CTX="${CTX_OVERRIDE:-131072}"
    CMD=("${CLEAN_DIR}/engines/llama-turbo3/bin/llama-server" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -ctk turbo3 -ctv turbo3 -c "$CTX" --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;
  strata)
    MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
    CTX="${CTX_OVERRIDE:-65536}"
    NOTES+=("Strata hybrid VRAM/RAM/SSD streaming (VRAM ceiling ${CEILING_GIB} GiB)")
    CMD=("${CLEAN_DIR}/engines/strata/bin/strata" --model "$MODEL" --max-context "$CTX" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;
  vllm)
    MODEL="${MODEL_OVERRIDE:-/models/hf-model}"
    if [[ -r "${MODEL}/config.json" ]]; then
      [[ -n "$ATTN_HEADS" ]] || ATTN_HEADS="$(python3 -c "import json; print(json.load(open('${MODEL}/config.json')).get('num_attention_heads',''))" 2>/dev/null || true)"
      [[ -n "$KV_HEADS" ]] || KV_HEADS="$(python3 -c "import json; print(json.load(open('${MODEL}/config.json')).get('num_key_value_heads',''))" 2>/dev/null || true)"
    fi
    if [[ "$N" -eq 3 ]]; then
      div3=1
      if [[ -z "$ATTN_HEADS" || -z "$KV_HEADS" ]] || (( ATTN_HEADS % 3 != 0 || KV_HEADS % 3 != 0 )); then div3=0; fi
      if [[ "$div3" -eq 0 ]]; then
        TP_SIZE=1; PP_SIZE=3; HIP_DEVS="0,1,2"
        NOTES+=("vLLM N=3 head-indivisibility guard -> PP=3 (--pipeline-parallel-size 3 --tensor-parallel-size 1) across all 3 GPUs")
      else
        TP_SIZE=3; PP_SIZE=1; HIP_DEVS="0,1,2"
        NOTES+=("vLLM TP=3 verified divisible (attn=${ATTN_HEADS}, kv=${KV_HEADS})")
      fi
    fi
    CTX="${CTX_OVERRIDE:-32768}"
    RENDER_GID="$(getent group render 2>/dev/null | cut -d: -f3 || echo 992)"
    VIDEO_GID="$(getent group video 2>/dev/null | cut -d: -f3 || echo 44)"
    CMD=(docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "${VIDEO_GID}" --group-add "${RENDER_GID}"
      --ipc=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined
      -e "HIP_VISIBLE_DEVICES=${HIP_DEVS}" -e "HSA_OVERRIDE_GFX_VERSION=9.0.6"
      -v "${MODELS_DIR}:/models:ro" -p "${HOST}:${PORT}:8000" "$VLLM_IMAGE"
      vllm serve "$MODEL" --tensor-parallel-size "$TP_SIZE" --pipeline-parallel-size "$PP_SIZE"
      --max-model-len "$CTX" --gpu-memory-utilization 0.90 "${EXTRA_ARGS[@]}")
    ;;
  *) echo "[mi50-launch] Unknown profile: ${PROFILE}" >&2; usage; exit 2 ;;
esac

echo "[mi50-launch] profile=${PROFILE} N=${N} ceiling=${CEILING_GIB}GiB TP=${TP_SIZE} PP=${PP_SIZE} HIP_VISIBLE_DEVICES=${HIP_DEVS} P2P_LINKS=${MI50_KFD_P2P_LINKS:-0}"
for n in "${NOTES[@]}"; do echo "[mi50-launch] NOTE: ${n}"; done
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[mi50-launch] DRY-RUN ENV: LD_LIBRARY_PATH=${RUNTIME_LD} HIP_VISIBLE_DEVICES=${HIP_DEVS} GGML_HIP_NO_VMM=1"
  printf '[mi50-launch] DRY-RUN CMD:'; printf ' %q' "${CMD[@]}"; echo ""
  exit 0
fi

export LD_LIBRARY_PATH="$RUNTIME_LD" ROCM_PATH="$THEROCK_DIR" HIP_VISIBLE_DEVICES="$HIP_DEVS" GGML_HIP_NO_VMM=1
exec "${CMD[@]}"
