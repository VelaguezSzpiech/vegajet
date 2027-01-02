#!/bin/bash
# pack3.sh  round 2: argument burst against single loads, arguments in card memory, empty launch, contiguous F32/BF16 loads, experts (first run)
B=/srv/dev-bulk/builds/hy41/kexp; export HY41_BASE=$B/hs/base/vj_kfd_base.hsaco; rc=0; N=vj_hy41_q8_row1_nb; t0=$SECONDS
R=$B/bin/hy41_row1_probe; arm() { echo "$1:$B/hs/$2/nb$3.hsaco:$N$3:$3"; }
D="$(arm old a1 12),$(arm old a1 8),$(arm old a1 24),$(arm burst b1 12),$(arm burst b1 8),$(arm burst b1 24)"
A=""; for k in gu23 down23 gu21 down21; do f=${k: -2}; n=iq4xs; [ $f = 21 ] && n=iq3s; o=${k%??}; d=0; [ $o = down ] && d=1
for a in e1 e2 e3; do A="$A,$a:$B/hs/$a/$k.hsaco:vj_hy41_${o}_row1_$n:$f:$d"; done; done
echo "## experts"; $B/bin/hy41_exp_probe --gpu "${A#,}" || rc=1
echo "## host arguments"; $R --gpu "$D,$(arm nop a1 12),$(arm ro b1r 12)" stack_w0,qakv,gate_w,ffn_in,ffn_out,out_w,qakv_gate || rc=1
echo "## arguments in card memory"; VJ_VRAM_KERNARG=1 $R --gpu "$D,$(arm nop a1 12)" stack_w0,qakv,gate_w,ffn_in,ffn_out,out_w,qakv_gate || rc=1
echo "## wide"; $R --gpu "$(arm m1 m2 12),$(arm m2 m3 12)" ffn_in,ffn_in_r,router,first,first_sh || rc=1
ITERS=8 $R --gpu "$(arm h1 h2 12),$(arm h2 h3 12)" head || rc=1
echo "all done after $((SECONDS-t0)) s"; exit $rc
