#!/bin/bash
# ab_q1.sh STEP_DIR POS KERNELLOG GGUF: compares VJ_IQ_PLANAR_Q1=0 vs 1 (fixed at load -> one process per arm).
# Optional env: ARMS="0 1" PL_IQ1S=0 REPS=41 PAUSE_SEC=20
set -u
P=/srv/dev/projects/ds41-iq1m
B="$1"; POS="$2"; KLOG="$3"; G="$4"
grep -qa '^ALL PASS' "$KLOG" || { echo "kernel test has not passed in $KLOG: stop"; exit 9; }
free_gib() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
[ "$(free_gib)" -ge 40 ] || { echo "only $(free_gib) GiB RAM free at start: stop"; exit 3; }
drained() { for f in /sys/class/drm/card[0-9]*/device/mem_info_vram_used; do [ "$(cat "$f")" -lt 1073741824 ] || return 1; done; }

for q1 in ${ARMS:-0 1}; do
  for i in $(seq 30); do drained && break; sleep 1; done
  drained || { echo "VRAM not drained before q1=$q1: stop"; exit 7; }
  echo "== ARM planar_q1=$q1 planar_iq1s=${PL_IQ1S:-0} pos=$POS start $(date +%T)"
  if [ "$POS" -gt 448 ]; then export VJ_IQ_PAUSE_SEC="${PAUSE_SEC:-30}"; fi
  VJ_IQ_EXACT=1 VJ_IQ_PLANAR="${PL_IQ1S:-0}" VJ_IQ_PLANAR_Q1="$q1" \
    VJ_IQ_VERIFY_FLOW=1 VJ_IQ_SWEEP_REPS="${REPS:-41}" VJ_IQ_CARD_LIMIT_GIB=31.5 \
    "$B/iq" --no-fallback --verify-sweep "$G" "$P/iq1s/work/place/S315.place" "$B/mod" \
    "$P/main/work/t26/in26/fit-code.in" "$POS"
  echo "== ARM planar_q1=$q1 planar_iq1s=${PL_IQ1S:-0} pos=$POS rc=$? end $(date +%T)"
done
