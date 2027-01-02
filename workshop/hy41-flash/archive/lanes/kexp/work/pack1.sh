#!/bin/bash
# pack1.sh  one card job, all variants of the round: dense Q8 (look-ahead 1, 2, read only), experts (look-ahead 1..3), router fused with ffn_in, head
B=/srv/dev-bulk/builds/hy41/kexp; export HY41_BASE=$B/hs/base/vj_kfd_base.hsaco; rc=0; N=vj_hy41_q8_row1_nb; A=""; t0=$SECONDS
for d in a1 a2 ro; do for n in 8 12 24; do A="$A,$d:$B/hs/$d/nb$n.hsaco:$N$n:$n"; done; done
$B/bin/hy41_row1_probe --gpu "${A#,}" gate_w,qakv,ffn_in,ffn_out,qb_w,out_w,out_s,gate_full,qakv_gate || rc=1
echo "dense done after $((SECONDS-t0)) s"; A=""
for k in gu23 down23 gu21 down21; do f=${k: -2}; n=iq4xs; [ $f = 21 ] && n=iq3s; o=${k%??}; d=0; [ $o = down ] && d=1
for a in e1 e2 e3; do A="$A,$a:$B/hs/$a/$k.hsaco:vj_hy41_${o}_row1_$n:$f:$d"; done; done
$B/bin/hy41_exp_probe --gpu "${A#,}" || rc=1
echo "experts done after $((SECONDS-t0)) s"
$B/bin/hy41_row1_probe --gpu m1:$B/hs/m1/nb12.hsaco:${N}12:12 ffn_in,ffn_in_r,router || rc=1
ITERS=8 $B/bin/hy41_row1_probe --gpu h1:$B/hs/h1/nb12.hsaco:${N}12:12 head || rc=1
echo "all done after $((SECONDS-t0)) s"; exit $rc
