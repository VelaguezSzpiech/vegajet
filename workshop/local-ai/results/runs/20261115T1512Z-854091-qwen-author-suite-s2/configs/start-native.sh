#!/usr/bin/env bash
# Native live-host launcher for castagna-qwen38-27b (no Docker).
# Preserves the same lease/guard/cap preflight as the old Docker start.sh.
# Environment: QWEN_SPLIT (tensor|layer|none), QWEN_DEVICES, QWEN_RUNTIME, DRY_RUN=1 prints the command.
set -euo pipefail
ROOT=$HOME/local-ai
BIN=$HOME/src/castagna-veloce/build-gfx906/bin
RUNTIME=${QWEN_RUNTIME:-$MNT/h/ai-runtime-work-59afbb/rocm-6.4.4/lib}
MODELS=$MNT/ai-active/LocalAI/models/castagna-qwen38-27b
SPLIT=${QWEN_SPLIT:-tensor}
DEVICES=${QWEN_DEVICES:-0,1}
case "$SPLIT" in tensor|layer|none) ;; *) echo 'Invalid QWEN_SPLIT' >&2; exit 2;; esac

# Runtime sanity: exported ROCm 6.4.4 libs must be present (HIP6 ABI; never mix with ~/rocm-7.2.1-v5).
for lib in libamdhip64.so.6.4.60404 librocblas.so.4 libhipblas.so.2; do
  [[ -e "$RUNTIME/$lib" ]] || { echo "Missing runtime lib: $RUNTIME/$lib (export incomplete?)" >&2; exit 1; }
done

args=("$BIN/llama-server"
  -m "$MODELS/Qwen3.8-27B-UD-Q4_K_XL.gguf"
  -ngl 999 -sm "$SPLIT" -fa on -c "${QWEN_CTX:-65536}" -ub 1024 --jinja -np 1
  --alias castagna-qwen38-27b --host 127.0.0.1 --port 8092)
if [[ ${QWEN_MTP:-1} == 1 ]]; then
  args+=(-md "$MODELS/MTP/mtp-Qwen3.8-27B-Q4_0.gguf"
    --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 999)
fi
if [[ ${VISION:-0} == 1 ]]; then args+=(--mmproj "$MODELS/mmproj-F16.gguf"); fi
if [[ ${QWEN_TRACE:-0} == 1 ]]; then args+=(-lv 4); fi
if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${args[@]}"; printf '\n'; exit; fi

# --- GPU lease + guard preflight (identical policy to the Docker launcher) ---
exec 9>"$ROOT/run/gpu.lock"
flock -n 9 || { echo 'GPU lease is held; coordinate with its owner.' >&2; exit 1; }
for flag in TRIPPED NO-GPU-STOP; do
  [[ ! -e "$ROOT/run/$flag" ]] || { echo "Blocked by $flag" >&2; exit 1; }
done
for service in mi50-guard mi50-vrmem1-watch vifted; do
  systemctl is-active --quiet "$service" || { echo "$service inactive" >&2; exit 1; }
done
[[ $(($(date +%s)-$(stat -c %Y "$ROOT/run/heartbeat"))) -lt 5 ]] || { echo 'Stale guard heartbeat' >&2; exit 1; }
for file in Qwen3.8-27B-UD-Q4_K_XL.gguf MTP/mtp-Qwen3.8-27B-Q4_0.gguf mmproj-F16.gguf; do
  [[ -f "$MODELS/$file.ok" ]] || { echo "Unverified model: $file" >&2; exit 1; }
done
count=0
for dev in /sys/bus/pci/devices/*; do
  [[ $(cat "$dev/vendor" 2>/dev/null) == 0x1002 && $(cat "$dev/device" 2>/dev/null) == 0x66a1 ]] || continue
  count=$((count+1))
  [[ $(cat "$dev/mem_info_vram_used") -lt 536870912 ]] || { echo "GPU busy: $dev" >&2; exit 1; }
  for cap in "$dev"/hwmon/hwmon*/power1_cap; do
    capw=$(( $(cat "$cap") / 1000000 ))
    [[ $capw == 100 || $capw == 150 ]] || { echo "Cap not a policy value (100/150W): $cap" >&2; exit 1; }
  done
done
[[ $count == 2 ]] || { echo "Expected two MI50s, found $count" >&2; exit 1; }

# --- Native execution: engine + exported ROCm 6.4.4 runtime, host KFD/DRI ---
export LD_LIBRARY_PATH="$BIN:$RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HIP_VISIBLE_DEVICES="$DEVICES" ROCR_VISIBLE_DEVICES="$DEVICES"
export GGML_CUDA_VIRTUAL_PER_GPU=1 LLAMA_TP_GROUP=2 LLAMA_CKPT_LAST_VERIFY=1
export HOME=${HOME:-$HOME} TMPDIR=${TMPDIR:-/tmp}
exec "${args[@]}"
