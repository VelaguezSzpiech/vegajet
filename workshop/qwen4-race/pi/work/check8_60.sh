#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
step(){
 local n=$1 sym=$2 opt=$3 msg=$4
 date; echo "$n"
 test ! -e "$n"; test -z "$(repo status --porcelain)"
 repo apply -C1 "../work/$n.patch"
 repo diff --check
 mkdir "$n"
 (nice -n19 sh ../../fused/work/check.sh "$PWD/../src" "$PWD/$n" > "$n/report" 2>&1 && echo 0 > "$n/rc" || echo 1 > "$n/rc") &
 wait $!
 grep -qx 0 "$n/rc"
 python3 ../../fused/work/waves.py "$n/vj_q4_${5:-gemv}.co" | grep -w "vj_q4_$sym" > "$n/waves"
 local v=$(awk '{print $4}' "$n/waves"); ((v>=28 && v<=40))
 awk -v sym="vj_q4_$sym" '$1 == sym && $5 == 0 {ok=1} END{exit !ok}' "$n/build.log"
 repo add -u; repo diff --cached --check
 for f in $(repo diff --cached --name-only); do repo show ":$f" | cmp - "$n/src/$f"; done
 repo commit -m "$msg"
 printf '\n- %s %s PASS (build, strict gate, both emulators). %s %s VGPR reserved, no scratch. Compare VJ_Q4_OLD_%s=1.\n' "$(repo rev-parse --short HEAD)" "$n" "$msg" "$v" "$opt" >> NOTES.md
}
step set60 set8_pair SET_PAIR8 'Share both K stripes across eight sibling projection waves for checks of five to eight rows'
step out60 out8_pair OUT_PAIR8 'Read output weights once for up to eight check rows'
step head60 head_signed8 HEAD_SIGNED8 'Center packed Q6K head weights once per eight-row tile' kquant
