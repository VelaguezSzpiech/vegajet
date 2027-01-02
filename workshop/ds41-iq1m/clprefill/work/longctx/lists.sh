#!/bin/bash
# lists.sh : launch lists of the draft loop's steps at 256K and 1M with the long-context switches (unionorder idxbatch idxsplit20 idxsplitlow longchain), one to six rows, build draft2 (read only).
# today = today's draft masks + long; new = + dense p8, csarows and the four expert switches (as arm 141); scan = new + idxscan (not part of the run)
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=$T/draft2; L=$T/longctx; R=/srv/dev/projects/ds41-iq1m; export TMPDIR=$L/tmp VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1; cd $T/pr2
A=$((1<<49|1<<45|7<<56)); P8=$((1<<63)); CR=$((1<<53)); SC=$((1<<54)); EX=$((1<<62|1<<43|1<<33|1<<36))
p=$1; m=$2; k=$p.$m; o=$([ $m = 1 ] && echo $((0x2000df597ffa|A)) || echo $((0x20005f5b5ffa|A))); n=$((o|P8)); [ $m -gt 1 ] && n=$((n|CR|EX)); s=$((n|SC))
run(){ rm -f $L/ll/$k.$1.tsv*; VJ_IQ_DENSE_P8=$3 timeout 280 setarch -R $L/order $D/mod $L/ll/$k.$1.tsv $p $m $2 > $L/ll/$k.$1.out 2>$L/ll/$k.$1.err; echo "$k $1 rc=$? $(grep -hE 'RECORDER|LONG_CHAIN|efused' $L/ll/$k.$1.err $L/ll/$k.$1.out | sort | uniq -c | head -2 | cut -c1-140 | tr '\n' ';')"
 [ -s $L/ll/$k.$1.tsv ] && echo "   order $(python3 -I $R/gate/order_check.py $L/ll/$k.$1.tsv 2>&1 | tail -1 | cut -c1-60) | lost $(python3 -I tests/lost_check.py $L/ll/$k.$1.tsv 2>&1 | tail -1 | cut -c1-60) | bounds $(python3 -I tests/bounds_check.py $L/ll/$k.$1.tsv.buf 2>&1 | tail -1 | cut -c1-90) | csa_rows $(grep -c csa_rows $L/ll/$k.$1.tsv) p8 $(grep -c q5k_p8 $L/ll/$k.$1.tsv) long_sel $(grep -c long_sel $L/ll/$k.$1.tsv) down_toks $(grep -c down_toks $L/ll/$k.$1.tsv)"; }
run today $o ${P8MODE:-0}; run new $n ${P8NEW:-3}; run scan $s ${P8NEW:-3}
st(){ VJ_IQ_DENSE_P8=${P8TURN:-2} timeout 280 setarch -R $L/order $D/mod /dev/null $p $m $1 lists $2 2>/dev/null | grep ^STEP; }
aa=$(st $o $o); ab=$(st $o $n); bb=$(st $n $n); echo "   $k in turn: $(wc -l <<<"$ab") steps, today 2,5,6 $([ -n "$aa" ] && [ "$(sed -n '2p;5,6p' <<<"$ab")" = "$(sed -n '2p;5,6p' <<<"$aa")" ] && echo SAME || echo DIFFERENT), new 4 $([ -n "$bb" ] && [ "$(sed -n 4p <<<"$ab")" = "$(sed -n 4p <<<"$bb")" ] && echo SAME || echo DIFFERENT)"
