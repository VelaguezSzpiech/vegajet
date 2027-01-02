#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
step(){
 local n=$1 k=$2 sym=$3 opt=$4 msg=$5
 date; echo "$n"
 if [[ $n == check56 ]]; then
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
 local v=''
 if [[ -n $sym ]]; then
   python3 ../../fused/work/waves.py "$n/vj_q4_$k.co" | grep -w "vj_q4_$sym" > "$n/waves"
   v=$(awk '{print $4}' "$n/waves"); ((v>=28 && v<=40))
   awk -v sym="vj_q4_$sym" '$1 == sym && $5 == 0 {ok=1} END{exit !ok}' "$n/build.log"
 fi
 repo add -u; repo diff --cached --check; repo commit -m "$msg"
 printf '\n- %s %s PASS (build, strict gate, both emulators). %s %s %s\n' "$(repo rev-parse --short HEAD)" "$n" "$msg" "${v:+$v VGPR reserved, no scratch.}" "${opt:+Compare VJ_Q4_OLD_$opt=1.}" >> NOTES.md
}
step check56 lin_attn verify_lanes '' 'Support eight-row checks and exact replay of seven accepted proposals'
step hc56 hc_ple hc_full8 HC_FULL8 'Use fixed LDS offsets for complete eight-row HC up tiles'
step plan56 moe router_packed8 PLAN8 'Join both four-row router tiles and plan up to eight rows in the last group'
step down56 gemv hc_down_ahead8 DOWN_AHEAD8 'Prefetch the following HC down activation pair for five to eight rows'
step conv56 lin_attn lin_conv_check8 CONV8 'Compute two four-row convolution windows in parallel for long checks'
step profile56 '' '' '' 'Profile eight-row checks with full and partial acceptance'
