#!/bin/bash
# dec2.sh POS ROWS: ship masks, today's recorder over clctx-all's engine; plus own negatives
B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; cd $B/chk; p=$1 m=$2 k=$1.$2; MA=/srv/dev-bulk/builds/ds41-iq1m-clctx/all2/mod; M=/srv/dev-bulk/builds/ds41-iq1m-clctx/ship1/mod
ship=$([ $m = 1 ] && echo $((0x7422000df597ffa)) || echo $((0x476228125f5b5ffa))); r="$k:"
g(){ env VJ_IQ_DENSE_P8=$4 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 300 setarch -R $1 $2 e/$k.$3.tsv $p $m $5 >e/$k.$3.out 2>&1 || echo "$k $3 FAILED $(tail -1 e/$k.$3.out|cut -c1-160)"; }
for v in "ship 0" "shipp8 1"; do set -- $v; g ./rec_all2 $MA A$1 $2 $ship; g ./rec_ship $M S$1 $2 $ship; cmp -s e/$k.S$1.tsv e/$k.A$1.tsv && cmp -s e/$k.S$1.tsv.buf e/$k.A$1.tsv.buf && r+=" $1 IDENT" || r+=" $1 DIFF"; r+="($(for c in "/srv/dev/projects/ds41-iq1m/gate/order_check.py tsv" "$B/audit/tests/lost_check.py tsv" "$B/audit/tests/bounds_check.py tsv.buf"; do set -- $1 $c; python3 -I $2 e/$k.S$1.$3 2>&1|tail -1|cut -c1-4; done|tr '\n' ' '))"; done
f=e/$k.Sship.tsv; r+=" csa_rows=$(grep -c csa_rows_ $f) csa_m6=$(grep -cE '	csa_m[1-6]' $f) gu_deal=$(grep -c gu_deal $f) down_toks=$(grep -c down_toks $f) gu_rows_q1=$(grep -c gu_rows_f32_q1 $f) idx_scan=$(grep -c 'idx_scan' $f) p8(off)=$(grep -c dense_q5k_p8 $f) p8(on)=$(grep -c dense_q5k_p8 e/$k.Sshipp8.tsv)"
echo "$r"
