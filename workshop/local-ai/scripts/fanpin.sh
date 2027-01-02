#!/bin/bash
# fanpin.sh — hold a pwm channel at a fixed duty against the board's
# SmartGuardian/EC supervisor, which rewrites pwm and auto_* registers
# every ~6-10 s on this board (observed 2026-11-08, it8792 pwm2).
# Resolves the hwmon path by chip name at start (indices shift across boots).
#
# usage: fanpin.sh <chip-name> <pwm-index> <duty-pct>
set -u
CHIP="${1:?chip name e.g. it8792}"
IDX="${2:?pwm index e.g. 2}"
PCT="${3:?duty 0-100}"
DUTY=$(( PCT * 255 / 100 ))

PWM=""
for h in /sys/class/hwmon/hwmon*; do
    if [ "$(cat "$h/name" 2>/dev/null)" = "$CHIP" ] && [ -f "$h/pwm${IDX}" ]; then
        PWM="$h/pwm${IDX}"
        break
    fi
done
[ -n "$PWM" ] || { echo "fanpin: $CHIP pwm${IDX} not found" >&2; exit 1; }

echo "fanpin: holding $PWM at ${PCT}% (${DUTY}/255)"
while true; do
    echo "$DUTY" > "$PWM" 2>/dev/null
    sleep 2
done
