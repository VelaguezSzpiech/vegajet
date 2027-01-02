#!/bin/bash
# dec.sh POS ROWS
B=/srv/dev-bulk/builds/ds41-iq1m-clrace3; cd $B/chk; p=$1 m=$2 k=$1.$2; C=/srv/dev-bulk/builds
MS=$C/ds41-iq1m-clprefill/m2/mods MA=$C/ds41-iq1m-clctx/all2/mod M=$C/ds41-iq1m-clctx/ship1/mod
live=$([ $m = 1 ] && echo $((0x2000df597ffa)) || echo $((0x20005f5b5ffa))); ship=$([ $m = 1 ] && echo $((0x7422000df597ffa)) || echo $((0x476228125f5b5ffa))); long=$((live|1<<49|1<<45|7<<56))
g(){ env AUDIT_ARGS=d/$k.$3.args VJ_IQ_DENSE_P8=$4 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 300 setarch -R $1 $2 d/$k.$3.tsv $p $m $5 >d/$k.$3.out 2>&1 || echo "$k $3 FAILED $(tail -1 d/$k.$3.out|cut -c1-160)"; }
r="$k:"
for v in "none 0 0" "live 0 $live" "long 0 $long" "ship 0 $ship" "shipp8 1 $ship"; do set -- $v
 g ./rec_ship $M S$1 $2 $3; g ./rec_all $MA A$1 $2 $3; if cmp -s d/$k.S$1.tsv d/$k.A$1.tsv && cmp -s d/$k.S$1.tsv.buf d/$k.A$1.tsv.buf; then r+=" all/$1 IDENT"; else r+=" all/$1 DIFF"; fi
 r+="($(python3 -I /srv/dev/projects/ds41-iq1m/gate/order_check.py d/$k.S$1.tsv 2>&1|tail -1|cut -c1-4),$(python3 -I $B/audit/tests/lost_check.py d/$k.S$1.tsv 2>&1|tail -1|cut -c1-4),$(python3 -I $B/audit/tests/bounds_check.py d/$k.S$1.tsv.buf 2>&1|tail -1|cut -c1-4))"
 case $1 in none|live|long) g ./rec_stag $MS T$1 0 $3; g ./rec_ship_st $M U$1 0 $3
  if cmp -s d/$k.T$1.args d/$k.U$1.args; then r+=" stag/$1 ARGS-IDENT[$(wc -l <d/$k.T$1.args)]"; else r+=" stag/$1 ARGS-DIFF[$(diff d/$k.T$1.args d/$k.U$1.args|grep -c '^<')/$(wc -l <d/$k.T$1.args)] $(python3 -I $B/audit/tests/same_math.py d/$k.T$1.tsv.buf d/$k.U$1.tsv.buf 2>&1|tail -1|cut -c1-60)"; fi;; esac
done; echo "$r"
