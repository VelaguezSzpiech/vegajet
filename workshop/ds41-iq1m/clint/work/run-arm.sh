#!/bin/bash
# One explicit clean timing or diagnostic run. No automatic retries of queued jobs.
set -eu
P=/srv/dev/projects/ds41-iq1m
d=${BUILD_ROOT:-$P/main/work/step}/${1:?build}; n=${2:?name}; pos=${3:?position}; mode=${4:?mode}
: "${VJ_DESC:?describe the test}"
grep -aq -- --no-fallback "$d/iq"
case ${PLACE_TAG:-S302} in
  S302) limit=30.2;;
  S315) limit=31.5;; # only to finish a comparison already started on S315
  *) exit 2;;
esac
args=(VJ_IQ_VERIFY_FLOW=1 VJ_IQ_CARD_LIMIT_GIB=$limit VJ_IQ_EXACT=1)
case $mode in
  parity) args+=(VJ_IQ_LAYER_DUMP=1 VJ_IQ_SWEEP_REPS=1); export VJ_KIND="exact: require all forty layers and scalar reference rows at position $pos";;
  clean) args+=(VJ_IQ_SWEEP_REPS=41);;
  *) exit 2;;
esac
if ((pos>448)); then args+=(VJ_IQ_PAUSE_SEC=45); fi
inputs=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*-00001-of-00005.gguf "$P/iq1s/work/place/${PLACE_TAG:-S302}.place" "$d/mod" "$P/main/work/t26/in26/fit-code.in" "$pos")
grep -q ' vj_kfd_base.hsaco$' "$d/mod/SHA256SUMS"
env "${args[@]}" "$d/iq" --no-fallback --dry "${inputs[@]}"
until awk '/MemAvailable/{exit ($2 < 41*1048576)}' /proc/meminfo; do sleep 5; done
VJ_LANE=clint "$P/card.sh" -c 0,1,2 -t 300 -d "$VJ_DESC" "$n" -- env "${args[@]}" "$d/iq" --no-fallback --verify-sweep "${inputs[@]}"
if [[ $mode == parity ]]; then python3 -I "$P/gate/parity.py" "$P/clint/work/cards/$n.log" "$pos"; fi
