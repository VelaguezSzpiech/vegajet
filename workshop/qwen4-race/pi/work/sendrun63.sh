#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
n=send63; opt=PRODUCER; msg='Send tagged raw attention and expert results directly from producer groups'
test -z "$(repo status --porcelain)"
repo apply -C1 "../work/$n.patch"
repo diff --check
o=build_$n
mkdir "$o"
(nice -n19 sh ../../fused/work/check.sh "$PWD/../src" "$PWD/$o" > "$o/report" 2>&1 && echo 0 > "$o/rc" || echo 1 > "$o/rc") &
wait $!
grep -qx 0 "$o/rc"
for sym in send_out send_down_q5k send_down_q6k send_pack_q5k send_pack_q6k ar_hc_receive; do
 case $sym in send_out) k=gemv;; ar_hc_receive) k=hc_ple;; *) k=kquant;; esac
 python3 ../../fused/work/waves.py "$o/vj_q4_$k.co" | grep -w "vj_q4_$sym" > "$o/wave_$sym"
 v=$(awk '{print $4}' "$o/wave_$sym"); ((v>=28 && v<=40))
 awk -v sym="vj_q4_$sym" '$1 == sym && $5 == 0 {ok=1} END{exit !ok}' "$o/build.log"
done
repo add -u; repo diff --cached --check
for f in $(repo diff --cached --name-only); do repo show ":$f" | cmp - "$o/src/$f"; done
repo commit -m "$msg"
printf '\n- READY %s %s PASS (build, strict gate, both emulators). %s. Coordinator compare VJ_Q4_OLD_%s=1 vs unset with E=$W/%s/vj_q4_engine and the UPDATE 63 commands.\n' "$(repo rev-parse --short HEAD)" "$n" "$msg" "$opt" "$o" >> NOTES.md
