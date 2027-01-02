#!/bin/bash
# order.sh POS ROWS off|chain|longsum|split|chain+split [old] : launch list of a real step and its race check. "old": queries back in the old space, must FAIL.
cd "$(dirname "$0")"; m=$(( $2 == 1 ? 0x5f597ffe : 0x5f5b5ffe )); b=$((0x2200000000000)); L=$((1<<58)); S=$((3<<56))
case $3 in off) ;; chain) b=$((b|L));; longsum) b=$((b|L|2*L));; split) b=$((b|S));; chain+split) b=$((b|L|S));; scan) b=$((b|L|S|(1<<54)));; all) b=$((b|L|S|(1<<54)|(1<<53)));; scan1) b=$((b|L|(1<<54)));; *) exit 2;; esac
d=tmp/lo2/$1.$2.$3${4:-}.tsv
VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 taskset -c 0-8,12-20 nice timeout 300 tmp/lo2/order ${MOD:-mod/u4} $d $1 $2 $((m|b)) ${4:-} 2>$d.err | tee $d.out || true
grep RECORDER $d.err; [[ -s $d ]] || exit 1; python3 -I ../../gate/order_check.py $d | cut -c1-260 | head -${N:-12}; python3 -I tidy/tests/lost_check.py $d | cut -c1-200 | tail -${N:-12}
