#!/usr/bin/env bash
set -euo pipefail
gpuq verify >/dev/null
awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} END{exit !(t==f)}' /proc/meminfo
for f in /sys/class/drm/card*/device/hwmon/hwmon*/temp3_input; do
  [ -r "$f" ] || continue
  t=$(cat "$f")
  (( t < 72000 )) || { echo "THERMAL GUARD: $f=$t" >&2; exit 1; }
done
