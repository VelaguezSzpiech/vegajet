#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
run() {
 local name=work/sc_${1}x${2}.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/scprobe "$1" "$2" > "$name" 2>&1
 if grep -q 'TIME INVALID' "$name"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$name"
}
run 30 8
best=$(awk '/^vj_q4_sc_[0-9]/ {print $4,$1}' work/sc_30x8.log | sort -n | head -1 | cut -d' ' -f2)
test -n "$best"
export TEST="$best"
for z in 4 16; do run 30 $z; done
z=$(awk '/^vj_q4_sc_[0-9]/ {print $4,FILENAME}' work/sc_30x{4,8,16}.log | sort -n | head -1 | cut -d'x' -f2 | cut -d. -f1)
export TEST="$best vj_q4_scores_packed"
run 16 8
if [ "$z" != 8 ]; then TEST="$best" run 16 "$z"; fi
echo "FINISHED $best z=$z"
