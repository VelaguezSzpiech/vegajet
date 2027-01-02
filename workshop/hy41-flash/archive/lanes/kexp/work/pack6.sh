#!/bin/bash
# Same seeded bytes, same ids, alternating unit and plane ABI. Run only through card.sh after cpu6 and gate6 pass.
set -eu
B=/srv/dev-bulk/builds/hy41/kexp
export VJ_VRAM_KERNARG=1 HY41_BASE=$B/hs/base/vj_kfd_base.hsaco
A=''
for pair in '18 iq3xxs' '22 iq2s' '16 iq2xxs' '21 iq3s' '23 iq4xs'; do
 read -r f n <<< "$pair"
 for d in 0 1; do
  o=gu; if ((d)); then o=down; [[ $f == 16 || $f == 22 ]] && continue; fi
  for a in c1 ro1 p1 rop1 c1; do
   suffix=''; [[ $a == *p1 ]] && suffix=:planes
   A="$A,$a:$B/hs/$a/$o$f.hsaco:vj_hy41_${o}_row1_$n:$f:$d$suffix"
  done
 done
done
"$B/bin/probe6" --gpu "${A#,}"
