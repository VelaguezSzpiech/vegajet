#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
while [ ! -s work/pjob5.log ] || ! grep -q '^rc=' work/prove5.log; do sleep 3; done
grep -q '^rc=0' work/pjob5.log && grep -q '^rc=0' work/prove5.log || exit 1
if grep -q 'TIME INVALID' work/forecast5_*.log; then echo 'TIME INVALID';exit 1;fi
run() {
 local name=work/prj${1}_${2}.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/project "$1" "$2" > "$name" 2>&1
 if grep -q 'TIME INVALID' "$name"; then echo 'TIME INVALID'; exit 1; fi
 grep '^vj' "$name"
}
run 30 0
best=$(awk '/^vj_q4_project_/ {print $4,$1}' work/prj30_0.log | sort -n | head -1 | cut -d' ' -f2)
test -n "$best"
export TEST="$best"
run 30 1
run 16 0
run 16 1
echo "FINISHED $best"
