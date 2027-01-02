#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
step(){
 local n=$1 sym=$2 opt=$3 msg=$4
 date; echo "$n"
 if [[ $n == hc60 ]]; then
   while [[ ! -s hc60/rc ]]; do sleep 8; done
 else
   test ! -e "$n"; test -z "$(repo status --porcelain)"
   repo apply -C1 "../work/$n.patch"
   repo diff --check
   mkdir "$n"
   (nice -n19 sh ../../fused/work/check.sh "$PWD/../src" "$PWD/$n" > "$n/report" 2>&1 && echo 0 > "$n/rc" || echo 1 > "$n/rc") &
   wait $!
 fi
 grep -qx 0 "$n/rc"
 python3 ../../fused/work/waves.py "$n/vj_q4_${5:-gemv}.co" | grep -w "vj_q4_$sym" > "$n/waves"
 local v=$(awk '{print $4}' "$n/waves"); ((v>=28 && v<=40))
 awk -v sym="vj_q4_$sym" '$1 == sym && $5 == 0 {ok=1} END{exit !ok}' "$n/build.log"
 repo add -u; repo diff --cached --check
 for f in $(repo diff --cached --name-only); do repo show ":$f" | cmp - "$n/src/$f"; done
 repo commit -m "$msg"
 printf '\n- %s %s PASS (build, strict gate, both emulators). %s %s VGPR reserved, no scratch. Compare VJ_Q4_OLD_%s=1.\n' "$(repo rev-parse --short HEAD)" "$n" "$msg" "$v" "$opt" >> NOTES.md
}
step hc60 hc_lanes8 HC_LANES8 'Reduce eight HC gates across the eight lanes of each dot product' hc_ple
step down60 down_full8 DOWN_FULL8 'Stage check-eight HC down activations in two four-row bursts'
step router60 router_rows8 ROUTER_ROWS8 'Pair router activation reads and logit reductions for checks of five to eight rows' moe
