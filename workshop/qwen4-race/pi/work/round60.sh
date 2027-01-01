#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
step(){
 local n=$1 k=$2 sym=$3 opt=$4 msg=$5
 date; echo "$n"
 if [[ $n == vocab60 || $n == norm60 ]]; then
   while [[ ! -s $n/rc ]]; do sleep 8; done
 else
   test ! -e "$n"; test -z "$(repo status --porcelain)"
   repo apply -C1 "../work/$n.patch"
   repo diff --check
   mkdir "$n"
   (nice -n19 sh ../../fused/work/check.sh "$PWD/../src" "$PWD/$n" > "$n/report" 2>&1 && echo 0 > "$n/rc" || echo 1 > "$n/rc") &
   wait $!
 fi
 grep -qx 0 "$n/rc"
 python3 ../../fused/work/waves.py "$n/vj_q4_$k.co" | grep -w "vj_q4_$sym" > "$n/waves"
 local v=$(awk '{print $4}' "$n/waves"); ((v>=28 && v<=40))
 awk -v sym="vj_q4_$sym" '$1 == sym && $5 == 0 {ok=1} END{exit !ok}' "$n/build.log"
 if [[ $n != vocab60 ]]; then repo add -u; fi
 repo diff --cached --check
 for f in $(repo diff --cached --name-only); do repo show ":$f" | cmp - "$n/src/$f"; done
 repo commit -m "$msg"
 printf '\n- %s %s PASS (build, strict gate, both emulators). %s %s VGPR reserved, no scratch. Compare VJ_Q4_OLD_%s=1.\n' "$(repo rev-parse --short HEAD)" "$n" "$msg" "$v" "$opt" >> NOTES.md
}
step vocab60 kquant head_retain DRAFT_VOCAB 'Balance compact MTP-only vocabulary shards in full-head tie order'
step norm60 hc_ple draft_norm NORM_STRIPES 'Quantize draft RMS norms in parallel output stripes'
step slots60 kquant draft_slots DRAFT_SLOTS 'Use nine parallel slots for draft Q5K expert and shared down products'
step mix60 kquant draft_mix DRAFT_MIX 'Compute all four Q5K draft mixer streams concurrently'
