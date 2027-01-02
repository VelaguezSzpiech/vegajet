#!/usr/bin/env bash
# OpenAI server stdio child. The systemd service holds run/gpu.lock for the resident lifetime.
# No clock/cap/fan writes. The measured 150 W configuration must already be applied.
set -euo pipefail
ROOT=$HOME/local-ai
IMAGE=${DSV41_IMAGE:-xxdoman/llama-mi50-rocm7.2:v5}
BIN_DIR=${DSV41_BIN_DIR:-$HOME/code/dsv41-offline-8122db/build-offline}
MODEL_DIR=$MNT/coding/models/dsv41-flash-1017-coder
STATE_DIR=$HOME/code/dsv41-offline-8122db/state
mkdir -p "$STATE_DIR/slots"
NAME=${STRATA_CONTAINER_NAME:-dsv41-serve}
[[ $NAME == dsv41-serve ]] || { echo 'Unexpected server container name' >&2; exit 1; }
for flag in TRIPPED NO-GPU-STOP; do
  [[ ! -e $ROOT/run/$flag ]] || { echo "Refusing start: $flag" >&2; exit 1; }
done
for unit in mi50-guard mi50-vrmem1-watch mi50-fan-curve; do
  systemctl is-active --quiet "$unit" || { echo "Refusing start: $unit inactive" >&2; exit 1; }
done
(( $(date +%s) - $(stat -c %Y "$ROOT/run/heartbeat") < 5 )) || { echo 'Stale guard heartbeat' >&2; exit 1; }
for d in <pci-45> <pci-48>; do
  caps=(/sys/bus/pci/devices/"$d"/hwmon/hwmon*/power1_cap)
  [[ $(cat "${caps[0]}") == 150000000 ]] || { echo "$d: expected existing 150W cap" >&2; exit 1; }
  (( $(cat /sys/bus/pci/devices/"$d"/mem_info_vram_used) < 1073741824 )) || { echo "$d: VRAM occupied" >&2; exit 1; }
  [[ $(awk '/^ue:/{print $2}' /sys/bus/pci/devices/"$d"/ras/umc_err_count) == 0 ]] || { echo "$d: uncorrectable errors present" >&2; exit 1; }
done
if sudo -n docker container inspect "$NAME" >/dev/null 2>&1; then
  echo "Refusing to replace existing container $NAME" >&2; exit 1
fi
[[ -x $BIN_DIR/strata-dsv41 ]] || { echo 'Binary missing' >&2; exit 1; }
envargs=()
while IFS= read -r kv; do case $kv in DS4_*|STRATA_*) envargs+=(-e "$kv");; esac; done < <(env)
# Exact immutable container id; cleanup cannot remove a later container that reused the name.
id=$(sudo -n docker create -i --init --name "$NAME" --network none \
  --user "$(id -u):$(id -g)" --group-add "$(getent group render | cut -d: -f3)" --group-add "$(getent group video | cut -d: -f3)" \
  --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined \
  -e HOME=/tmp -e DS4_COPY_PIN=0 -e DS4_STORE_ZC=0 -e STRATA_ARENA_PIN_GIB=none \
  -e HIP_VISIBLE_DEVICES=0,1 -e ROCR_VISIBLE_DEVICES=0,1 "${envargs[@]}" -e STRATA_DS4_SLOT_DIR="$STATE_DIR/slots" \
  -v "$BIN_DIR":/opt/dsv41/bin:ro -v "$MODEL_DIR":"$MODEL_DIR":ro -v "$STATE_DIR":"$STATE_DIR" \
  --entrypoint /opt/dsv41/bin/strata-dsv41 "$IMAGE" "$@")
cleanup() { sudo -n docker rm -f "$id" >/dev/null 2>&1 || :; }
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
set +e
sudo -n docker start -a -i "$id"
client_status=$?
status=$(sudo -n docker inspect --format '{{.State.ExitCode}}' "$id" 2>/dev/null)
set -e
[[ $status =~ ^[0-9]+$ ]] || status=$client_status
if [[ $status == 134 || $status == 139 ]]; then
  [[ -e $ROOT/run/TRIPPED ]] || printf '%s dsv41 engine failure exit=%s\n' "$(date +%s)" "$status" | sudo -n tee "$ROOT/run/TRIPPED" >/dev/null
fi
exit "$status"
