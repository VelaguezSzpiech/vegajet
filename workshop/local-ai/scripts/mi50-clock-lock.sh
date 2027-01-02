#!/usr/bin/env bash
# Pin both MI50 (1002:66a1) DPM states to "high" so HBM2 stays at its configured top DPM state and
# fclk/socclk stay at peak between token batches. Volatile: the driver resets
# the level to "auto" at every boot, hence the systemd unit.
#
# Deliberately does NOT touch the power cap (owned by mi50-power-cap.service,
# policy 200 W) and does NOT attempt pp_table/OverDrive clock changes
# (amdgpu.ppfeaturemask is 0xfff7bfff, and pp_od_clk_voltage is absent).
set -u

TARGETS=()
for i in $(seq 1 120); do
  TARGETS=()
  for d in /sys/class/drm/card*/device; do
    [ -r "$d/vendor" ] || continue
    [ "$(cat "$d/vendor")" = "0x1002" ] || continue
    [ "$(cat "$d/device")" = "0x66a1" ] || continue
    [ -w "$d/power_dpm_force_performance_level" ] || continue
    TARGETS+=("$d/power_dpm_force_performance_level")
  done
  [ "${#TARGETS[@]}" -ge 2 ] && break
  sleep 1
done

if [ "${#TARGETS[@]}" -lt 2 ]; then
  echo "mi50-clock-lock: only ${#TARGETS[@]} MI50 DPM node(s) found, expected 2" >&2
  exit 1
fi

for node in "${TARGETS[@]}"; do
  echo high > "$node"
  echo "mi50-clock-lock: ${node%/power_dpm_force_performance_level} -> $(cat "$node")"
done
