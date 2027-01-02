#!/usr/bin/env bash
# clock_trace.sh — 1 s telemetry trace for the MI50 during a run.
#
#   scripts/clock_trace.sh <out.csv> [interval_s]
#
# Schema (and the units are converted, because sysfs is NOT in them — audit finding 6):
#   sysfs freq*_input  = Hz      -> sclk_mhz / mclk_mhz
#   sysfs temp*_input  = m°C     -> edge_c / junction_c / mem_c   (labels read, not assumed)
#   sysfs power1_input = µW      -> power_w
# The previous version labelled Hz as MHz, so clock_stats.py's "mclk <= 350" could never fire.
# Card is resolved through scripts/mi50-sysfs.sh — no hard-coded card0/hwmon7.
set -uo pipefail
ROOT=${ROOT:-$HOME/local-ai}
# shellcheck source=mi50-sysfs.sh
source "$ROOT/scripts/mi50-sysfs.sh"
OUT=${1:?usage: clock_trace.sh <out.csv> [interval]}
INTERVAL=${2:-1}
H=$MI50_HWMON

label_of () { # $1 = index (1,2,3) -> label name, lowercased; falls back to tempN
  local f="$H/temp$1_label"
  if [[ -f $f ]]; then tr '[:upper:]' '[:lower:]' < "$f"; else echo "temp$1"; fi
}

pick () { # $1 = wanted label -> the temp input of that sensor, or empty
  local i l
  for i in 1 2 3 4 5 6; do
    l=$(label_of "$i")
    [[ $l == "$1" ]] && { echo "$H/temp${i}_input"; return; }
  done
}

EDGE=$(pick edge); JUNC=$(pick junction); MEM=$(pick mem)
printf 'time,busy,sclk_mhz,mclk_mhz,edge_c,junction_c,mem_c,power_w\n' > "$OUT"
while true; do
  rd () { local f=$1; [[ -n $f && -r $f ]] && cat "$f" || echo ""; }
  ms_to_c () { local v; v=$(rd "$1"); [[ -n $v ]] && echo "scale=1; $v/1000" | bc || echo ""; }
  hz_to_mhz () { local v; v=$(rd "$1"); [[ -n $v ]] && echo $(( v / 1000000 )) || echo ""; }
  uw_to_w () { local v; v=$(rd "${H}/power1_input"); [[ -n $v ]] && echo "scale=1; $v/1000000" | bc || echo ""; }
  printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$(date +%T)" \
    "$(cat "$MI50_PCI/gpu_busy_percent" 2>/dev/null)" \
    "$(hz_to_mhz "$H/freq1_input")" \
    "$(hz_to_mhz "$H/freq2_input")" \
    "$(ms_to_c "$EDGE")" "$(ms_to_c "$JUNC")" "$(ms_to_c "$MEM")" \
    "$(uw_to_w)" >> "$OUT"
  sleep "$INTERVAL"
done
