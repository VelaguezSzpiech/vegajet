#!/bin/bash
# pack4.sh  NOT RUN YET: experts IQ4_XS and IQ3_S (look-ahead 1 and 2, read only), arguments on the card, small and large activations. Submit through card.sh -d "..."
B=/srv/dev-bulk/builds/hy41/kexp; export HY41_BASE=$B/hs/base/vj_kfd_base.hsaco VJ_VRAM_KERNARG=1; rc=0; E=$B/bin/hy41_exp_probe
arms() { A=""; for k in gu23 down23 gu21 down21; do f=${k: -2}; n=iq4xs; [ $f = 21 ] && n=iq3s; o=${k%??}; d=0; [ $o = down ] && d=1
for a in $1; do [ $a$k = e2down21 ] && continue; A="$A,${a/ero/ro}:$B/hs/$a/$k.hsaco:vj_hy41_${o}_row1_$n:$f:$d"; done; done; echo "${A#,}"; }
$E --gpu "$(arms "e1 e2 ero")" || rc=1
for x in 1e-3 1e-5 30; do echo "## activations times $x"; XSCALE=$x ITERS=16 $E --gpu "$(arms e1)" || rc=1; done
exit $rc
