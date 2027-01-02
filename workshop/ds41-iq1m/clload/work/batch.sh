#!/bin/bash
# Coordinator only: batch.sh NAME "SENTENCE" [ENV=..]...: V5, same reference as norm.sh.
set -e
W=/srv/dev/projects/ds41-iq1m/clload/work; N=$1 D=$2; shift 2; [ -e $W/cards/$N.log ] && { echo exists; exit 2; }
M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf P=/srv/dev/projects/ds41-iq1m/iq1s/work/place/S302.place
export VJ_ALLOW_GPU=1 VJ_IQ_VERIFY_FLOW=1 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=11 VJ_IQ_EXACT=1; for e in "$@"; do export "$e"; done
B=$W/b/V5
[[ ${#D} -ge 20 && ${#D} -le 256 && -z ${GPUQ_CARDS:-} ]] || exit 2
export VJ_KIND="load: $D"
VJ_LANE=clload python3 "$W/../../card_gate.py" clload || exit 7
for stop in "$W/NO-CARDS" "$W/../../main/work/overnight/CARDS_DOWN"; do [[ ! -e $stop ]] || exit 4; done
cmd=("$B/iq" --no-fallback --verify-sweep "$M" "$P" "$B/mod" "${IN:-/srv/dev/projects/ds41-iq1m/main/work/t26/in26/fit-code.in}" 16)
python3 -I "$W/../../preflight.py" "${cmd[@]}"
python3 -I "$W/../../preflight.py" "$B/holder/vj_holder" --mod "$B/holder/mod"
rc=0
gpuq-batch --holder "$B/holder/vj_holder --model $M --place $P --limit 30.2" --guard "python3 -B /srv/dev-bulk/vj-ds41-swarm/live_ds41/08c4a71e/guarded.py" --max-sec 240 --attached-sec 120 --wait 3600 --purpose lane-clload-$N --desc "$D" -- ${WRAP:+"$WRAP"} "${cmd[@]}" > "$W/cards/$N.log" 2>&1 || rc=$?
echo "rc=$rc" >> "$W/cards/$N.log"
exit "$rc"
