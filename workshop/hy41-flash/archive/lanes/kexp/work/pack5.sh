#!/bin/bash
set -eu
B=/srv/dev-bulk/builds/hy41/kexp
export VJ_VRAM_KERNARG=1 HY41_BASE=$B/hs/base/vj_kfd_base.hsaco
arms() {
 local pair f n d o a A=''
 for pair in '18 iq3xxs' '22 iq2s' '16 iq2xxs' '21 iq3s' '23 iq4xs'; do
  read -r f n <<< "$pair"
  for d in 0 1; do
   o=gu; if ((d)); then o=down; [[ $f == 16 || $f == 22 ]] && continue; fi
   for a in "$@"; do A="$A,$a:$B/hs/$a/$o$f.hsaco:vj_hy41_${o}_row1_$n:$f:$d"; done
  done
 done
 echo "${A#,}"
}
rc=0
$B/bin/probe5 --gpu "$(arms c1 ro1)" || rc=1
for s in 1e-5 1e-3 30; do
 echo "## scale $s"
 XSCALE=$s ITERS=16 $B/bin/probe5 --gpu "$(arms c1)" || rc=1
done
exit $rc
