#!/usr/bin/env bash
# gpu-common.sh — shared preflight/state helpers for the Ornith scripts on the MI50.
# Sourced, never executed.
#
# Sysfs comes from scripts/mi50-sysfs.sh (1eed0d's shared resolver: 1002:66a1 -> MI50_PCI etc.),
# so nothing here hard-codes card0 or hwmon7 (audit finding 7).
# Units on this box, checked: freq Hz, temp m°C, power µW (see clock_trace.sh).
#
#   DPM_POLICY  auto (leave current policy) | high (soft limits) | profile_peak (stock profiling states, gating disabled)
#   DPM_STATE   run/ornith-dpm-before — written by start, used by stop in a FRESH process
#   NO_GPU_STOP run/NO-GPU-STOP — present means no GPU work at all (dry runs excepted)
#   GPU_LEASE   ~/.omp/run/leases/gpu.json — the real lease (the run/gpu-lease path never existed)

ROOT=${ROOT:-$HOME/local-ai}
# shellcheck source=mi50-sysfs.sh
source "$ROOT/scripts/mi50-sysfs.sh"
DPM_POLICY=${DPM_POLICY:-auto}
DPM_STATE=${DPM_STATE:-$ROOT/run/ornith-dpm-before}
NO_GPU_STOP=${NO_GPU_STOP:-$ROOT/run/NO-GPU-STOP}
GPU_LEASE=${GPU_LEASE:-$HOME/.omp/run/leases/gpu.json}
MY_SESSION=${OMP_SESSION_ID:-}

gpu_cap_w()    { echo $(( $(cat "$MI50_CAP") / 1000000 )); }
gpu_busy()     { cat "$MI50_PCI/gpu_busy_percent" 2>/dev/null || echo "?"; }
gpu_vram_mib() { echo $(( $(cat "$MI50_VRAM_USED") >> 20 )); }
gpu_dpm_get()  { cat "$MI50_DPM" 2>/dev/null || echo auto; }
gpu_dpm_set()  { echo "$1" | sudo -n tee "$MI50_DPM" >/dev/null; }

dpm_save() { gpu_dpm_get > "$DPM_STATE"; echo "[state] DPM before = $(cat "$DPM_STATE")"; }
dpm_apply_policy() {
  dpm_save
  case "$DPM_POLICY" in
    high|profile_peak)
      gpu_dpm_set "$DPM_POLICY" || return 1
      [[ $(gpu_dpm_get) == "$DPM_POLICY" ]] || { echo "REFUSED: DPM policy readback mismatch" >&2; return 1; }
      echo "[state] DPM $DPM_POLICY (readback verified)" ;;
    auto) echo "[state] DPM left as $(gpu_dpm_get) (DPM_POLICY=auto)" ;;
    *)    echo "REFUSED: DPM_POLICY must be auto, high or profile_peak" >&2; return 2 ;;
  esac
}
dpm_restore() {
  local want=auto
  [[ -f $DPM_STATE ]] && want=$(cat "$DPM_STATE")
  gpu_dpm_set "$want" && echo "[state] DPM restored to $want"
  rm -f "$DPM_STATE"
}

gpu_stop_check() { [[ -e $NO_GPU_STOP ]] && return 1; return 0; }

# Lease: refuse only if a DIFFERENT session holds it. Never delete a peer's (audit 9).
gpu_lease_check() {
  [[ -f $GPU_LEASE ]] || return 0
  [[ -n $MY_SESSION ]] || { echo "OMP_SESSION_ID unset: cannot tell whose lease this is"; return 1; }
  python3 - "$GPU_LEASE" "$MY_SESSION" <<'PY'
import json, sys
path, mine = sys.argv[1], sys.argv[2]
try:
    d = json.load(open(path))
except Exception:
    sys.exit(0)
if str(d.get("sessionId", "")) == mine:
    sys.exit(0)
print(f"lease held by session {str(d.get('sessionId',''))[:12]} pid {d.get('pid','?')}: {str(d.get('command',''))[:60]}")
sys.exit(3)
PY
}

gpu_preflight() {
  local mem hb age cap why
  gpu_stop_check || { echo "REFUSED: $NO_GPU_STOP present (user stop)"; return 1; }
  systemctl is-active --quiet mi50-guard || { echo "REFUSED: mi50-guard inactive"; return 1; }
  [[ -e $ROOT/run/TRIPPED ]] && { echo "REFUSED: run/TRIPPED exists"; return 1; }
  hb=$ROOT/run/heartbeat
  [[ -f $hb ]] || { echo "REFUSED: no run/heartbeat"; return 1; }
  age=$(( $(date +%s) - $(stat -c %Y "$hb") ))
  (( age < 120 )) || { echo "REFUSED: heartbeat ${age}s old"; return 1; }
  cap=$(gpu_cap_w)
  (( cap > 0 && cap <= 200 )) || { echo "REFUSED: cap ${cap} W invalid or > 200 W"; return 1; }
  mem=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
  (( mem >= ${MIN_MEM_GIB:-44} )) || { echo "REFUSED: MemAvailable ${mem} GiB < ${MIN_MEM_GIB:-44}"; return 1; }
  why=$(gpu_lease_check) || { echo "REFUSED: $why"; return 1; }
  echo "[ok] guard active, no TRIPPED, heartbeat ${age}s, cap ${cap} W, MemAvailable ${mem} GiB, dpm $(gpu_dpm_get), policy $DPM_POLICY"
  return 0
}
