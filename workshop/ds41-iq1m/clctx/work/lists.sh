#!/bin/bash
# lists.sh POS ROWS BIT... : launch lists (names, grids, spans, waits) of a step with today's switches against the same with BIT on; for one row they must be the same.
cd "$(dirname "$0")"; m=$(( $2 == 1 ? 0x70220005f597ffe : 0x70220005f5b5ffe )); on=$m; for b in "${@:3}"; do on=$((on|(1<<b))); done
i=0; for x in $m $on; do i=$((i+1)); d=tmp/lo2/lists.$1.$2.$i.tsv
 setarch -R env VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 taskset -c 0-8,12-20 nice timeout 300 tmp/lo2/order ${MOD:-mod/r5} $d $1 $2 $x 2>$d.err || { tail -3 $d.err; exit 1; }; done
if cmp tmp/lo2/lists.$1.$2.{1,2}.tsv && cmp tmp/lo2/lists.$1.$2.{1,2}.tsv.buf; then echo "SAME lists pos=$1 rows=$2 bits=${*:3}"; else echo "DIFFERENT lists pos=$1 rows=$2 bits=${*:3}: $(diff tmp/lo2/lists.$1.$2.{1,2}.tsv | grep -c '^[<>]') lines"; fi
for x in $m $on; do VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 setarch -R taskset -c 0-8,12-20 nice timeout 300 tmp/lo2/order ${MOD:-mod/r5} /dev/null $1 $2 $m lists $x 2>/dev/null | grep ^STEP > tmp/lo2/series.$x; done
[[ $(wc -l < tmp/lo2/series.$m) == 6 ]] && diff tmp/lo2/series.$m tmp/lo2/series.$on >/dev/null && echo "SAME series A A B B A A" || echo "DIFFERENT series"
awk '{n=0;c=0;for(i=3;i<=NF;i++){split($i,a,":");n+=a[2];if(a[1]=="kfd_memcpy_u32")c=a[2]}print "  step",$2,"launches",n,"copies",c}' tmp/lo2/series.$on
