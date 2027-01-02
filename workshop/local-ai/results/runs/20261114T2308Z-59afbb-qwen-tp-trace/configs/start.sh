#!/usr/bin/env bash
set -euo pipefail
ROOT=$HOME/local-ai
BIN=$HOME/src/castagna-veloce/build-gfx906/bin
MODELS=$MNT/ai-active/LocalAI/models/castagna-qwen38-27b
IMAGE=sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c
SPLIT=${QWEN_SPLIT:-tensor}
DEVICES=${QWEN_DEVICES:-0,1}
case "$SPLIT" in tensor|layer|none) ;; *) echo 'Invalid QWEN_SPLIT' >&2; exit 2;; esac
args=(sudo -n docker run --rm --init --name castagna-qwen27b-59afbb
  --network host --read-only --tmpfs /tmp:rw,nosuid,size=256m
  --user "$(id -u):$(id -g)" --group-add 992 --group-add 44
  --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1
  --memory 40g --memory-swap 40g
  -v "$BIN:/engine:ro" -v "$MODELS:/models:ro"
  -e HOME=/tmp -e TMPDIR=/tmp -e LD_LIBRARY_PATH=/engine:/opt/rocm-6.4.4/lib
  -e HIP_VISIBLE_DEVICES="$DEVICES" -e ROCR_VISIBLE_DEVICES="$DEVICES"
  -e GGML_CUDA_VIRTUAL_PER_GPU=1 -e LLAMA_TP_GROUP=2 -e LLAMA_CKPT_LAST_VERIFY=1
  --entrypoint /engine/llama-server "$IMAGE"
  -m $AI_MODELS/Qwen3.8-27B-UD-Q4_K_XL.gguf
  -ngl 999 -sm "$SPLIT" -fa on -c 65536 -ub 1024 --jinja -np 1
  -md $AI_MODELS/MTP/mtp-Qwen3.8-27B-Q4_0.gguf
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-ngl 999
  --alias castagna-qwen38-27b --host 127.0.0.1 --port 8092)
if [[ ${VISION:-0} == 1 ]]; then args+=(--mmproj $AI_MODELS/mmproj-F16.gguf); fi
if [[ ${QWEN_TRACE:-0} == 1 ]]; then args+=(-lv 4); fi
if [[ ${DRY_RUN:-0} == 1 ]]; then printf '%q ' "${args[@]}"; printf '\n'; exit; fi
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
    [[ $(cat "$cap") == 150000000 ]] || { echo "Expected 150W cap: $cap" >&2; exit 1; }
  done
done
[[ $count == 2 ]] || { echo "Expected two MI50s, found $count" >&2; exit 1; }
# Keep the lease in this parent until Docker exits; never stop another endpoint.
"${args[@]}"
