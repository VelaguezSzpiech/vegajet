#!/bin/bash
# erun.sh LOGNAME "ARMDIR ..." "gu23 down23 ..."   expert kernels on one card
B=/srv/dev-bulk/builds/hy41/kexp; A=""; for k in $3; do f=${k: -2}; n=iq4xs; [ $f = 21 ] && n=iq3s; o=${k%??}; d=0; [ $o = down ] && d=1
for a in $2; do A="$A,$a:$B/hs/$a/$k.hsaco:vj_hy41_${o}_row1_$n:$f:$d"; done; done
cd /srv/dev/projects/hy41-flash/kexp/work; TAIL=300 /srv/dev/projects/hy41-flash/card.sh -c ${CARD:-1} -t 120 "$1" -- env HY41_BASE=$B/hs/base/vj_kfd_base.hsaco $B/bin/hy41_exp_probe --gpu "${A#,}"
