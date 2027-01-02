#!/usr/bin/env bash
# Dynamic 2-to-3 AMD MI50 (gfx906) Tier 1 Unified Inference Launcher
# Reads /run/mi50/topology.env and scales dynamically across N in {2, 3} with zero recompilation.
#
# Enforces:
#  - VBIOS parity check from /run/mi50/topology.env
#  - Explicit headless binary GiB VRAM ceilings (62.5 GiB at N=2, 93.8 GiB at N=3)
#  - Engram NVMe-mmap guard (enforces --no-mlock and refuses --mlock on hy4-flash)
#  - rb4 (ruquant) strict TP=2 pinning (HIP_VISIBLE_DEVICES=0,1 even when MI50_COUNT=3)
#  - vLLM N=3 head-divisibility guard: uses TP=3 when heads % 3 == 0, else PP=3
#    (--pipeline-parallel-size 3 --tensor-parallel-size 1, HIP_VISIBLE_DEVICES=0,1,2)
#  - Numeric render (992) and video (44) GIDs passed to Docker
#  - Auto-promotion from 64 GiB (N=2) to 96 GiB (N=3) quant/context profiles
set -euo pipefail

TOPO_ENV="${MI50_TOPO_ENV:-/run/mi50/topology.env}"
BLUEPRINT_DIR="${MI50_BLUEPRINT_DIR:-$MNT/coding/projects/mi50-blueprint}"
THEROCK_DIR="${THEROCK_DIR:-$HOME/therock-7.12}"
MODELS_DIR="${MI50_MODELS_DIR:-/models}"
VLLM_IMAGE="${MI50_VLLM_IMAGE:-unverbraucht/vllm-gfx906:0.28.0-4b7e0b7eb2}"

DRY_RUN=0
ALLOW_OVERCOMMIT=0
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
  qwen38         Qwen3.8-27B / Qwen3.8-Flash-Next (danielhanchen qwen4exp/mtp + SOLVE_TRI fallback)
  hy4-flash      Tencent HY4-Flash (PR #32517 + SOLVE_TRI fallback + Engram NVMe-mmap guard)
  rb4            mx-llama.cpp ruquant W4A4/RB4 (strictly pinned to TP=2 even when N=3)
  gyro-l         agentionai/llama.cpp TQ3_0 Gyro-L engine
  turbo3         arte-fact/llamacpp-gfx-906-turbo long-context turbo3 KV engine
  strata         Niko1221/Strata hybrid VRAM/RAM/SSD MoE streaming engine
  vllm           unverbraucht/vllm-gfx906 Docker server (N=3: TP=3 if heads%3==0 else PP=3)

Options:
  --model <path>        Override GGUF / HF model path
  --port <port>         Listen port (default: 8080)
  --host <host>         Bind host (default: 127.0.0.1)
  --ctx <tokens>        Override context length
  --heads <int>         vLLM num_attention_heads (auto-read from config.json if present)
  --kv-heads <int>      vLLM num_key_value_heads (auto-read from config.json if present)
  --simulate-n <2|3>    Simulate MI50_COUNT for dry-run / Day-15 testing
  --allow-overcommit    Warn instead of refusing if model weights exceed usable VRAM ceiling
  --dry-run             Print resolved topology, env, and exact command without executing
  -h, --help            Show this help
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
    --allow-overcommit) ALLOW_OVERCOMMIT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

# 1. Load topology from /run/mi50/topology.env
if [[ ! -r "$TOPO_ENV" ]]; then
  echo "[mi50-launch] FATAL: ${TOPO_ENV} not found. Run /usr/local/sbin/mi50-autosetup.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$TOPO_ENV"

if [[ "${MI50_VBIOS_PARITY:-UNKNOWN}" != "OK" ]]; then
  echo "[mi50-launch] FATAL: MI50_VBIOS_PARITY=${MI50_VBIOS_PARITY:-UNKNOWN} — refusing launch." >&2
  exit 42
fi

N="${MI50_COUNT}"
if [[ -n "$SIMULATE_N" ]]; then
  N="$SIMULATE_N"
fi

case "$N" in
  2) USABLE_VRAM_GIB="62.5"; ALL_HIP_DEVS="0,1"; ALL_SPLIT="1,1" ;;
  3) USABLE_VRAM_GIB="93.8"; ALL_HIP_DEVS="0,1,2"; ALL_SPLIT="1,1,1" ;;
  *)
    USABLE_VRAM_GIB="$(awk -v n="$N" 'BEGIN {printf "%.1f", n * 31.25}')"
    ALL_HIP_DEVS="$(seq -s, 0 $((N - 1)))"
    ALL_SPLIT="$(python3 -c "print(','.join(['1']*int($N)))")"
    ;;
esac

# Prefer TheRock 7.12 rootless runtime if installed
RUNTIME_LD="${THEROCK_DIR}/lib:${THEROCK_DIR}/lib64:${LD_LIBRARY_PATH:-}"
if [[ ! -d "${THEROCK_DIR}/lib" ]]; then
  RUNTIME_LD="/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
fi

pick_model() {
  # Pick first existing path from candidate list
  for cand in "$@"; do
    [[ -e "$cand" ]] && { echo "$cand"; return 0; }
  done
  echo "$1"
}

measure_model_bytes() {
  local p="$1"
  if [[ -f "$p" ]]; then
    # Sum all shards if split GGUF (*-00001-of-0000N.gguf)
    if [[ "$p" =~ ^(.+)-[0-9]{5}-of-[0-9]{5}\.gguf$ ]]; then
      local prefix="${BASH_REMATCH[1]}"
      local sum=0 f sz
      shopt -s nullglob
      for f in "${prefix}"-*-of-*.gguf; do
        sz="$(stat -Lc%s "$f" 2>/dev/null || echo 0)"
        sum=$((sum + sz))
      done
      shopt -u nullglob
      echo "$sum"
    else
      stat -Lc%s "$p" 2>/dev/null || echo 0
    fi
  elif [[ -d "$p" ]]; then
    local sum=0 f sz
    while IFS= read -r -d '' f; do
      sz="$(stat -Lc%s "$f" 2>/dev/null || echo 0)"
      sum=$((sum + sz))
    done < <(find "$p" -maxdepth 2 -type f \( -name '*.safetensors' -o -name '*.bin' -o -name '*.gguf' \) -print0 2>/dev/null)
    echo "$sum"
  else
    echo 0
  fi
}

ENGINE_BIN=""
HIP_DEVS="$ALL_HIP_DEVS"
TENSOR_SPLIT="$ALL_SPLIT"
TP_SIZE="$N"
PP_SIZE=1
ACTIVE_GPUS="$N"
VRAM_CEILING_GIB="$USABLE_VRAM_GIB"
VRAM_STREAMING=0
CTX="65536"
CMD=()
NOTES=()

case "$PROFILE" in
  rb4)
    # Blueprint rule: rb4 (ruquant) MUST remain pinned to TP=2 even when MI50_COUNT=3
    ENGINE_BIN="${BLUEPRINT_DIR}/engines/mx-llama-ruquant/build/bin/llama-server"
    HIP_DEVS="0,1"
    TENSOR_SPLIT="1,1"
    TP_SIZE=2
    PP_SIZE=1
    ACTIVE_GPUS=2
    VRAM_CEILING_GIB="62.5"
    if [[ "$N" -ge 3 ]]; then
      NOTES+=("rb4 TP=2 pin enforced: using HIP_VISIBLE_DEVICES=0,1 (ignoring GPU 2 on N=${N} host; VRAM ceiling=62.5 GiB)")
    fi
    MODEL="${MODEL_OVERRIDE:-$(pick_model \
      "${MODELS_DIR}/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf" \
      "$MNT/ai-test/models-test/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")}"
    CTX="${CTX_OVERRIDE:-65536}"
    CMD=("$ENGINE_BIN" -m "$MODEL" -ngl 999 -sm tensor --tensor-split "$TENSOR_SPLIT" -fa on -c "$CTX" --no-mlock --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;

  ornith)
    ENGINE_BIN="${BLUEPRINT_DIR}/engines/mx-llama-ruquant/build/bin/llama-server"
    if [[ "$N" -ge 3 ]]; then
      MODEL="${MODEL_OVERRIDE:-$(pick_model \
        "${MODELS_DIR}/ornith122b-q4/Ornith-122B-UD-Q4_K_XL.gguf" \
        "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
      CTX="${CTX_OVERRIDE:-262144}"
      NOTES+=("N=3 auto-promotion: 93.8 GiB VRAM budget, promoted quant/262K ctx")
    else
      MODEL="${MODEL_OVERRIDE:-$(pick_model \
        "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
      CTX="${CTX_OVERRIDE:-131072}"
      NOTES+=("N=2 profile: 62.5 GiB VRAM budget")
    fi
    CMD=("$ENGINE_BIN" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -ctk f16 -ctv f16 -c "$CTX" --no-mlock --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;

  qwen38)
    ENGINE_BIN="${BLUEPRINT_DIR}/engines/llama-qwen4exp-mtp/build/bin/llama-server"
    if [[ "$N" -ge 3 ]]; then
      MODEL="${MODEL_OVERRIDE:-$(pick_model \
        "${MODELS_DIR}/qwen38-flash-next/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf" \
        "${MODELS_DIR}/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")}"
      CTX="${CTX_OVERRIDE:-131072}"
      NOTES+=("N=3 auto-promotion: 93.8 GiB VRAM budget (SOLVE_TRI CPU fallback active)")
    else
      MODEL="${MODEL_OVERRIDE:-$(pick_model \
        "${MODELS_DIR}/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf" \
        "$MNT/ai-test/models-test/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")}"
      CTX="${CTX_OVERRIDE:-65536}"
      NOTES+=("N=2 profile: 62.5 GiB VRAM budget (SOLVE_TRI CPU fallback active)")
    fi
    CMD=("$ENGINE_BIN" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -c "$CTX" --no-mlock --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;

  hy4-flash)
    ENGINE_BIN="${BLUEPRINT_DIR}/engines/llama-hy-v4-flash/build/bin/llama-server"
    VRAM_STREAMING=1
    # Guardrail #4: NEVER pin AngelSlim's 59.05 GiB FP8 Engram into 64 GiB DDR4
    for arg in "${EXTRA_ARGS[@]}"; do
      if [[ "$arg" == "--mlock" ]]; then
        echo "[mi50-launch] FATAL: --mlock is forbidden on hy4-flash (would pin 59.05 GiB FP8 Engram into 64 GiB DDR4). Keep --no-mlock." >&2
        exit 44
      fi
    done
    if [[ "$N" -ge 3 ]]; then
      MODEL="${MODEL_OVERRIDE:-$(pick_model \
        "${MODELS_DIR}/hy4-flash/Hy4-flash-Q4_K_M.gguf" \
        "${MODELS_DIR}/hy4-flash/Hy4-flash-IQ3_XS.gguf")}"
      CTX="${CTX_OVERRIDE:-131072}"
      NOTES+=("N=3 auto-promotion: 93.8 GiB VRAM budget; Engram strictly NVMe-mmap'd (--no-mlock enforced)")
    else
      MODEL="${MODEL_OVERRIDE:-$(pick_model \
        "${MODELS_DIR}/hy4-flash/Hy4-flash-IQ3_XS.gguf" \
        "${MODELS_DIR}/hy4-flash/Hy4-flash-Q4_K_M.gguf")}"
      CTX="${CTX_OVERRIDE:-65536}"
      NOTES+=("N=2 profile: 62.5 GiB VRAM budget; Engram strictly NVMe-mmap'd (--no-mlock enforced)")
    fi
    CMD=("$ENGINE_BIN" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -c "$CTX" --no-mlock --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;

  gyro-l)
    ENGINE_BIN="${BLUEPRINT_DIR}/engines/llama-gyro-l/build/bin/llama-server"
    MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/gyro-l/model-TQ3_0.gguf" "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
    CTX="${CTX_OVERRIDE:-65536}"
    CMD=("$ENGINE_BIN" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -c "$CTX" --no-mlock --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;

  turbo3)
    ENGINE_BIN="${BLUEPRINT_DIR}/engines/llama-turbo3/llama-cpp-gfx906-turbo/build/bin/llama-server"
    MODEL="${MODEL_OVERRIDE:-$(pick_model "${MODELS_DIR}/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf" "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
    CTX="${CTX_OVERRIDE:-131072}"
    NOTES+=("turbo3 KV cache enabled (-ctk turbo3 -ctv turbo3)")
    CMD=("$ENGINE_BIN" -m "$MODEL" -ngl 999 -sm layer --tensor-split "$TENSOR_SPLIT" -fa on -ctk turbo3 -ctv turbo3 -c "$CTX" --no-mlock --host "$HOST" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;

  strata)
    ENGINE_BIN="${BLUEPRINT_DIR}/engines/strata/engine/build/strata"
    VRAM_STREAMING=1
    MODEL="${MODEL_OVERRIDE:-$(pick_model \
      "$MNT/coding/models/dsv41-flash-1017-coder/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" \
      "${MODELS_DIR}/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf")}"
    CTX="${CTX_OVERRIDE:-65536}"
    NOTES+=("Strata gfx906 hybrid VRAM/RAM/SSD streaming (N=${N}, usable=${VRAM_CEILING_GIB} GiB)")
    CMD=("$ENGINE_BIN" --model "$MODEL" --max-context "$CTX" --port "$PORT" "${EXTRA_ARGS[@]}")
    ;;

  vllm)
    MODEL="${MODEL_OVERRIDE:-/models/hf-model}"
    # Auto-inspect config.json if present for num_attention_heads & num_key_value_heads
    if [[ -r "${MODEL}/config.json" ]]; then
      if [[ -z "$ATTN_HEADS" ]]; then
        ATTN_HEADS="$(python3 -c "import json; d=json.load(open('${MODEL}/config.json')); print(d.get('num_attention_heads',''))" 2>/dev/null || true)"
      fi
      if [[ -z "$KV_HEADS" ]]; then
        KV_HEADS="$(python3 -c "import json; d=json.load(open('${MODEL}/config.json')); print(d.get('num_key_value_heads', d.get('num_attention_heads','')))" 2>/dev/null || true)"
      fi
    fi
    # Guard vLLM N=3 head-divisibility:
    # - If both attn_heads & kv_heads are known and divisible by 3 -> TP=3 across 0,1,2
    # - Otherwise (indivisible or unknown) -> PP=3 (--pipeline-parallel-size 3 --tensor-parallel-size 1) across all 3 GPUs (0,1,2)
    HIP_DEVS="$ALL_HIP_DEVS"
    if [[ "$N" -eq 3 ]]; then
      if [[ "$ATTN_HEADS" =~ ^[0-9]+$ && "$KV_HEADS" =~ ^[0-9]+$ ]] && (( ATTN_HEADS % 3 == 0 && KV_HEADS % 3 == 0 )); then
        TP_SIZE=3
        PP_SIZE=1
        HIP_DEVS="0,1,2"
        NOTES+=("vLLM TP=3 verified divisible (attn_heads=${ATTN_HEADS}, kv_heads=${KV_HEADS}; HIP_VISIBLE_DEVICES=0,1,2)")
      elif [[ -n "$ATTN_HEADS" || -n "$KV_HEADS" ]]; then
        TP_SIZE=1
        PP_SIZE=3
        HIP_DEVS="0,1,2"
        NOTES+=("vLLM N=3 head-indivisibility guard (attn_heads=${ATTN_HEADS:-?}, kv_heads=${KV_HEADS:-?} not divisible by 3) -> PP=3 (--pipeline-parallel-size 3 --tensor-parallel-size 1, HIP_VISIBLE_DEVICES=0,1,2)")
      else
        TP_SIZE=1
        PP_SIZE=3
        HIP_DEVS="0,1,2"
        NOTES+=("vLLM N=3 safety default (head counts unknown; pass --heads/--kv-heads or config.json for TP=3) -> PP=3 (--pipeline-parallel-size 3 --tensor-parallel-size 1, HIP_VISIBLE_DEVICES=0,1,2)")
      fi
    else
      TP_SIZE="$N"
      PP_SIZE=1
    fi
    CTX="${CTX_OVERRIDE:-32768}"
    RENDER_GID="$(getent group render 2>/dev/null | cut -d: -f3 || true)"
    [[ "$RENDER_GID" =~ ^[0-9]+$ ]] || RENDER_GID="992"
    VIDEO_GID="$(getent group video 2>/dev/null | cut -d: -f3 || true)"
    [[ "$VIDEO_GID" =~ ^[0-9]+$ ]] || VIDEO_GID="44"
    VLLM_PARALLEL_ARGS=()
    if [[ "$PP_SIZE" -gt 1 ]]; then
      VLLM_PARALLEL_ARGS=(--pipeline-parallel-size "$PP_SIZE" --tensor-parallel-size "$TP_SIZE")
    else
      VLLM_PARALLEL_ARGS=(--tensor-parallel-size "$TP_SIZE")
    fi
    CMD=(docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "${VIDEO_GID}" --group-add "${RENDER_GID}"
      --ipc=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined
      -e "HIP_VISIBLE_DEVICES=${HIP_DEVS}"
      -e "HSA_OVERRIDE_GFX_VERSION=9.0.6"
      -v "${MODELS_DIR}:/models:ro"
      -p "${HOST}:${PORT}:8000"
      "$VLLM_IMAGE"
      vllm serve "$MODEL" "${VLLM_PARALLEL_ARGS[@]}" --max-model-len "$CTX" --gpu-memory-utilization 0.90 "${EXTRA_ARGS[@]}")
    ;;

  *)
    echo "[mi50-launch] Unknown profile: ${PROFILE}" >&2
    usage
    exit 2
    ;;
esac

# 2. Explicit VRAM ceiling check (62.5 GiB at N=2, 93.8 GiB at N=3; 62.5 GiB for rb4 TP=2 pin)
MODEL_BYTES="$(measure_model_bytes "$MODEL")"
if [[ "$MODEL_BYTES" -gt 0 ]]; then
  MODEL_GIB="$(awk -v b="$MODEL_BYTES" 'BEGIN {printf "%.2f", b / 1073741824}')"
  OVER_CEILING="$(awk -v m="$MODEL_GIB" -v c="$VRAM_CEILING_GIB" 'BEGIN {print (m > c) ? 1 : 0}')"
  NEAR_CEILING="$(awk -v m="$MODEL_GIB" -v c="$VRAM_CEILING_GIB" 'BEGIN {print (m > c * 0.90) ? 1 : 0}')"
  if [[ "$OVER_CEILING" -eq 1 ]]; then
    if [[ "$VRAM_STREAMING" -eq 1 ]]; then
      NOTES+=("VRAM ceiling advisory: model ${MODEL_GIB} GiB > ${VRAM_CEILING_GIB} GiB (${ACTIVE_GPUS}x MI50); relying on ${PROFILE} hybrid/NVMe-mmap streaming")
    elif [[ "$ALLOW_OVERCOMMIT" -eq 1 ]]; then
      NOTES+=("WARN: model weights ${MODEL_GIB} GiB exceed usable VRAM ceiling ${VRAM_CEILING_GIB} GiB (${ACTIVE_GPUS}x MI50); --allow-overcommit enabled")
    else
      echo "[mi50-launch] FATAL: model weights (${MODEL_GIB} GiB) exceed usable VRAM ceiling (${VRAM_CEILING_GIB} GiB for ${ACTIVE_GPUS}x MI50) on profile=${PROFILE}. Refusing launch (pass --allow-overcommit to override)." >&2
      exit 43
    fi
  elif [[ "$NEAR_CEILING" -eq 1 && "$VRAM_STREAMING" -eq 0 ]]; then
    NOTES+=("WARN: model weights ${MODEL_GIB} GiB approach ${VRAM_CEILING_GIB} GiB ceiling (${ACTIVE_GPUS}x MI50); verify KV cache headroom")
  else
    NOTES+=("VRAM ceiling check OK: model ${MODEL_GIB} GiB <= ${VRAM_CEILING_GIB} GiB ceiling (${ACTIVE_GPUS}x MI50)")
  fi
else
  NOTES+=("VRAM ceiling enforced at ${VRAM_CEILING_GIB} GiB (${ACTIVE_GPUS}x MI50); model path not present on disk for size pre-check")
fi

echo "[mi50-launch] profile=${PROFILE} N=${N} (active_gpus=${ACTIVE_GPUS}, ceiling=${VRAM_CEILING_GIB} GiB) TP=${TP_SIZE} PP=${PP_SIZE} HIP_VISIBLE_DEVICES=${HIP_DEVS} P2P_LINKS=${MI50_KFD_P2P_LINKS:-0}"
for note in "${NOTES[@]}"; do
  echo "[mi50-launch] NOTE: ${note}"
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[mi50-launch] DRY-RUN ENV: LD_LIBRARY_PATH=${RUNTIME_LD} HIP_VISIBLE_DEVICES=${HIP_DEVS} GGML_HIP_NO_VMM=1"
  printf '[mi50-launch] DRY-RUN CMD:'
  printf ' %q' "${CMD[@]}"
  echo ""
  exit 0
fi

export LD_LIBRARY_PATH="$RUNTIME_LD"
export ROCM_PATH="$THEROCK_DIR"
export HIP_VISIBLE_DEVICES="$HIP_DEVS"
export GGML_HIP_NO_VMM=1
exec "${CMD[@]}"
