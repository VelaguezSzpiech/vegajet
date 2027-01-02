#!/usr/bin/env bash
# ornith-model.sh — start/stop/status for Ornith-1.5-122B on the MI50.
#
#   scripts/ornith-model.sh strata|strata-split|llama|stop|status
#   SHIPPED=1 scripts/ornith-model.sh strata     # the IMAGE's own engine (negative control)
#   DRY_RUN=1 …                                  # print the plan, touch NOTHING (no DPM, no docker)
#
# Audit-driven design (2026-11-09):
#   * a successful start leaves the engine RUNNING - there is no EXIT trap that tears it down (B2);
#   * `stop` works from a fresh process: it removes the container and restores DPM from
#     run/ornith-dpm-before, which the start writes (B2);
#   * DRY_RUN returns before any DPM write or `docker run` (B1);
#   * hwmon is resolved through the card's PCI path, lease through ~/.omp/run/leases/gpu.json (7, 10);
#   * SHIPPED=1 makes the shipped-engine negative control possible at all (B5).
#
# Provenance tags on every value: [measured] [derived] [external] [inference].
set -uo pipefail
ROOT=${ROOT:-$HOME/local-ai}
# shellcheck source=gpu-common.sh
source "$ROOT/scripts/gpu-common.sh"

IMG_STRATA=xxdoman/strata-mi50:latest
IMG_LLAMA=xxdoman/llama-mi50-rocm7.2:v5
MODEL=$AI_MODELS/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf
MODEL_HOST=$MNT/d/LocalAI/models/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf
ENGINE_BIN=${STRATA_ENGINE_BIN:-$HOME/src/strata-ornith-9986/build-gfx906/strata}
ENGINE_BIN_SPLIT=${STRATA_ENGINE_BIN_SPLIT:-$HOME/src/strata-ornith-split-git/build-gfx906/strata}
PORT=${PORT:-8080}
WORK=$ROOT/run/ornith-model
NAME=${NAME:-ornith-model}
CTX=${CTX:-16384}
T=${T:-12}                      # [external] 12 physical cores; 16 = SMT over-subscription
MIN_MEM_GIB=${MIN_MEM_GIB:-44}  # [derived] ~21 GB pinned + page cache/desktop

die () { echo "REFUSED: $*" >&2; exit 2; }

# ---- budget: every term named, nothing implicit -----------------------------------------
# experts: 49 layers x 256 experts x 3 612 672 B  = 42.2 GiB [verified from the GGUF]
# dense 6.4 GB [derived], engine buffers 1.1 GB [external], rocBLAS workspace 0.6 GB and
# HIP context 0.3 GB [inference, sized from the engine's own 1.1 GiB buffer note],
# q36 KV fp16 ~24.4 KB/pos [derived; q36 has no --kv], llama MTP block 1266 MiB [measured].
budget () { python3 - "$1" "$2" <<'PY'
import sys
ctx = int(sys.argv[1]); mode = sys.argv[2]; gb = 1 << 30
dense, ebuf, ws, hctx, per_layer, layers, ne = 6.4, 1.1, 0.6, 0.3, 3612672, 49, 256
kv = ctx * 53248 / 1e9      # fp32 KV in q36: 4096 B/pos/layer x 13 attn layers
free = 32 - dense - kv - ebuf - ws - hctx
S = max(0, min(ne, int(free * gb / (layers * per_layer))))
mtp = 1266 / 1024                      # GiB
kv_q8 = ctx * 3.2 / 262144
free_llama = 32 - dense - kv_q8 - mtp - 1.0
ncmoe = max(1, min(49, layers - max(0, int(free_llama * 1024 / 882)) + 2))   # +2 margin
print(S if mode == "strata" else ncmoe, f"{kv:.1f}", f"{free:.1f}")
PY
}

engine_args_strata () { # $1 = split?0/1
  local slots kv free
  read -r slots kv free <<<"$(budget "$CTX" strata)"
  # split subtracts its own sp_room from VRAM (q36_engine.cu:3405) -> explicit slots over-commit
  # engine auto by default: the explicit estimate is printed for comparison only, and an
  # explicit value is opt-in via SLOTS (with fp32 KV the 262K estimate is ~58, not 108)
  [[ ${1:-0} == 1 ]] && slots=0 || slots=${SLOTS:-0}
  # MTP is a launcher variable so the "mtp 0/1/2" arm is expressible (audit)
  local mtp=${MTP:-1}
  local mtpflag=(); [[ $mtp != 0 ]] && mtpflag=(--mtp "$mtp")
  echo "--model $MODEL --expert-slots $slots --cpu-threads $T ${mtpflag[*]:-} --max-context $CTX"
}

engine_args_llama () {
  local ncmoe kv free
  read -r ncmoe kv free <<<"$(budget "$CTX" llama)"
  ncmoe=${NCMOE:-$ncmoe}
  # -ctk/-ctv: f16 for a GATE reference so it matches q36's fp16 KV (audit major 4);
  #            q8_0 otherwise, where llama.cpp can quantise KV and q36 cannot.
  local kvt=${KVT:-q8_0}
  echo "-ngl 99 --n-cpu-moe $ncmoe -t $T -c $CTX -ctk $kvt -ctv $kvt -fa on -ub 2048 -b 4096 --jinja -np 1 --spec-type draft-mtp --spec-draft-n-max 1"
}

start_strata () {
  local split=${1:-0} args; args=$(engine_args_strata "$split")
  mkdir -p "$WORK"
  python3 - "$WORK/strata-config.json" "$PORT" $args <<'PY'
import json, sys
out, port, args = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
json.dump({"exe": "/opt/strata/engine/strata", "args": args, "cwd": "/opt/strata",
           "host": "127.0.0.1", "port": port, "api_key": "0", "log": "/work/strata.log"},
          open(out, "w"), indent=1)
PY
  local mounts=() bin=$ENGINE_BIN
  [[ $split == 1 ]] && bin=$ENGINE_BIN_SPLIT
  if [[ ${SHIPPED:-0} == 1 ]]; then
    echo "[plan] engine = SHIPPED 0.1.55 from the image (negative control; expected: load refusal)"
  else
    mounts=(-v "$bin":/opt/strata/engine/strata:ro)
    echo "[plan] engine = patched $bin"
  fi
  local envs=(-e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e ENGINE_PORT="$PORT")
  [[ $split == 1 ]] && envs+=(-e STRATA_Q36_SPLIT=1 -e STRATA_Q36_SPLIT_CACHE_MB=2048)
  local cmd=(sudo -n docker run -d --name "$NAME" --device=/dev/kfd --device=/dev/dri
    --ipc=host --ulimit memlock=-1 --network host --user 1000:1000 --group-add 992 --group-add 44
    "${envs[@]}" "${mounts[@]}" -v $MNT/d/LocalAI/models:/models:ro -v "$WORK":/work "$IMG_STRATA")
  printf '[plan] %s\n' "${cmd[*]}"
  [[ ${DRY_RUN:-0} == 1 ]] && return 0
  [[ -x $bin || ${SHIPPED:-0} == 1 ]] || die "engine not built: $bin"
  launch "${cmd[@]}"
}

start_llama () {
  local args; args=$(engine_args_llama)
  local cmd=(sudo -n docker run -d --name "$NAME" --device=/dev/kfd --device=/dev/dri
    --ipc=host --ulimit memlock=-1 --network host --user 1000:1000 --group-add 992 --group-add 44
    -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -v $MNT/d/LocalAI/models:/models:ro
    --entrypoint /app/llama-server "$IMG_LLAMA" -m "$MODEL" $args --host 127.0.0.1 --port "$PORT")
  printf '[plan] %s\n' "${cmd[*]}"
  [[ ${DRY_RUN:-0} == 1 ]] && return 0
  launch "${cmd[@]}"
}

launch () {
  dpm_save
  gpu_dpm_set high
  "${@}" || { dpm_restore; die "docker run failed"; }
  # a failure while waiting must not leave a half-started engine behind, but a SUCCESS must stay up (B2)
  trap 'stop_all' INT TERM HUP
  wait_up
  trap - INT TERM HUP
  echo "[up] engine running as container $NAME on :$PORT; run '$0 stop' to finish"
}

stop_all () {
  sudo -n docker rm -f "$NAME" >/dev/null 2>&1
  dpm_restore
  echo "[stop] container $NAME removed, DPM restored"
}

wait_up () {
  local i chosen
  for i in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 || \
       curl -s "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then
      echo "[up] answering on :$PORT after ${i}s"; break
    fi
    sleep 1
    (( i == 300 )) && { echo "[fail] no answer in 300s"; sudo -n docker logs "$NAME" 2>&1 | tail -15; stop_all; return 3; }
  done
  chosen=$(sudo -n docker logs "$NAME" 2>&1 | awk '/hybrid experts:/{for(k=1;k<=NF;k++) if($k=="experts:") {print $(k+1)"/"$(k+3); exit}}')
  if [[ -n $chosen ]]; then echo "[engine] slots per layer chosen by the engine: $chosen"
  else echo "[engine] no slot line in the log (all resident, or shipped engine)"; fi
  echo "dpm=$(gpu_dpm_get) busy=$(gpu_busy) vram=$(gpu_vram_mib)MiB" | tee "$WORK/state.txt"
}

status_model () {
  sudo -n docker ps --format '{{.Names}} {{.Status}}' | grep -E "^$NAME " || echo "stopped"
  echo "dpm=$(gpu_dpm_get) busy=$(gpu_busy) vram=$(gpu_vram_mib)MiB cap=$(gpu_cap_w)W"
  curl -s "http://127.0.0.1:$PORT/health" | head -c 160; echo
}

case "${1:-}" in
  strata|strata-split|llama)
    mode=$1
    split=0; [[ $mode == strata-split ]] && split=1
    if [[ ${DRY_RUN:-0} == 1 ]]; then
      echo "[dry-run] plan only: no DPM write, no docker, no state change (audit B1)"
      [[ -e $NO_GPU_STOP ]] && echo "[dry-run] note: $NO_GPU_STOP present, a real start would be refused"
      read -r _slots _kv _free <<<"$(budget "$CTX" strata)"
      read -r _ncmoe _ _ <<<"$(budget "$CTX" llama)"
      echo "[budget] ESTIMATE (engine auto decides): CTX=$CTX fp32 KV ~${_kv} GB, free ~${_free} GB -> q36 slots ~${_slots}/256; llama --n-cpu-moe ~${_ncmoe}"
      if [[ $mode == llama ]]; then start_llama; else start_strata "$split"; fi
      exit 0
    fi
    gpu_preflight || exit 2
    if [[ $mode == llama ]]; then start_llama; else start_strata "$split"; fi
    ;;
  stop)   stop_all ;;
  status) status_model ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
