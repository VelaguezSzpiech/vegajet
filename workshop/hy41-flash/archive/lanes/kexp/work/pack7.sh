#!/bin/bash
# IQ2_S dictionary variants. Call only via card.sh after cpudict.log + strict gate.
set -eu
B=/srv/dev-bulk/builds/hy41/kexp
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 HY41_BASE=$B/hs/base/vj_kfd_base.hsaco
A=''
for a in c1 d1 d2 rod1 p1 dp1 dp2 rodp1 c1; do
 suffix=''; [[ $a == *p* ]] && suffix=:planes
 A="$A,$a:$B/hs/$a/gu22.hsaco:vj_hy41_gu_row1_iq2s:22:0$suffix"
done
E=$B/bin/probe6
if [[ ${1:-} == role60 ]]; then
 E=$B/bin/probe7
 for d in 0 1; do
  o=gu; if ((d)); then o=down; fi
  for a in c1 r60; do
   suffix=''; [[ $a == r60 ]] && suffix=:role60
   A="$A,$a:$B/hs/$a/${o}23.hsaco:vj_hy41_${o}_row1_iq4xs:23:$d$suffix"
  done
 done
fi
echo '## VJ_CODE_VRAM=0 control'
VJ_CODE_VRAM=0 "$E" --gpu "${A#,}"
echo '## VJ_CODE_VRAM=1'
"$E" --gpu "${A#,}"
XSCALE=1e-5 ITERS=16 "$E" --gpu "${A#,}"
