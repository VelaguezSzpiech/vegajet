#!/bin/bash
# check_ship.sh : CPU checks of iq1m/clctx-ship (ship1/) against staging (clprefill merge/, engine objects m2/obj, read only) and against iq1m/clctx-all (all2/)
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; C=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/ship; D=$T/ship1; R=/srv/dev/projects/ds41-iq1m; export TMPDIR=$T/tmp; mkdir -p $D/p $D/l; A=$((1<<49|1<<45|7<<56))
O(){ ls $1/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'; }
echo "== prompt: the same test program over staging's engine and over the merged one, every launch dumped"
b(){ (cd $1; g++ -std=c++17 -O2 -fopenmp -I$2 -I$1 -I$1/include -I$1/tools -I/usr/include/libdrm -o $4 $1/tests/test_iq_tile_bounds.cpp $(O $3) -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -4); }
b $C/merge $C/gbuild-m/generated $C/m2/obj $D/t/bounds_staging & b $S $T/gbuild-ship/generated $D/obj $D/t/bounds_ship; wait
mkdir -p $D/p/a $D/p/b; VJ_ORDER_DUMP=$D/p/a/p1200 $D/t/bounds_staging $C/m2/mods > $D/p/staging.log 2>&1 & p=$!; VJ_ORDER_DUMP=$D/p/b/p1200 $D/t/bounds_ship $D/mod > $D/p/ship.log 2>&1; echo "ship rc=$?"; wait $p; echo "staging rc=$?"
echo "dumps: $(ls $D/p/a | wc -l) and $(ls $D/p/b | wc -l), different: $(for f in $(ls $D/p/a); do python3 $C/listcmp.py $D/p/a/$f $D/p/b/$f >/dev/null 2>&1 || echo $f; done | tr '\n' ' ')"
VJ_DEFAULT_ONLY=1 $D/t/bounds_ship $D/mod > $D/p/default.log 2>&1; echo "prompt default rc=$? $(grep -E 'PASS|FAIL' $D/p/default.log | tail -1 | cut -c1-200)"
VJ_DEFAULT_ONLY=1 VJ_IQ_DENSE_P8=1 $D/t/bounds_ship $D/mod > $D/p/p8.log 2>&1; echo "prompt on p8 matrices rc=$? $(grep -E 'PASS|FAIL' $D/p/p8.log | tail -1 | cut -c1-240)"
echo "== decode lists, 1 to 6 rows"
one(){ local p=$1 m=$2 k=$1.$2 l=$([ $2 = 1 ] && echo $((0x2000df597ffa)) || echo $((0x20005f5b5ffa))) o; o=$((l|A)); local n=$((o|1<<53|1<<54|1<<63)); [ $m -gt 1 ] && n=$((n|1<<62|1<<36)); local r="$k:"
 g(){ env VJ_IQ_DENSE_P8=$4 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 300 setarch -R $1 $2 $D/l/$k.$3.tsv $p $m $5 >/dev/null 2>$D/l/$k.$3.err || echo "$k $3 FAILED $(tail -1 $D/l/$k.$3.err | cut -c1-160)"; }
 c(){ python3 $C/listcmp.py $D/l/$k.$1.tsv $D/l/$k.$2.tsv 2>&1 | tail -1 | cut -c1-60; }
 for v in "none 0 0" "live 0 $l" "long 0 $o" "ship 0 $([ $m = 1 ] && echo 523015694847672314 || echo 5143717783784873978)" "ship-p8 1 $([ $m = 1 ] && echo 523015694847672314 || echo 5143717783784873978)" "everything 1 $n"; do set -- $v; g $D/list/order $D/mod s 0 0 >/dev/null; g $D/list/order $D/mod new $2 $3; g $T/all2/list/order_every $T/all2/mod all $2 $3; r+=" | $1: as clctx-all $(c all new)"
  r+=" ($(python3 -I $R/gate/order_check.py $D/l/$k.new.tsv 2>&1 | tail -1 | cut -c1-10), $(python3 -I $S/tests/lost_check.py $D/l/$k.new.tsv 2>&1 | tail -1 | cut -c1-9), $(python3 -I $S/tests/bounds_check.py $D/l/$k.new.tsv.buf 2>&1 | tail -1 | cut -c1-11))"; done; echo "$r"; }
export -f one; export T C D S R A; cd $S; for p in 1200 12480 262200 1047920; do for m in 1 2 3 4 5 6; do echo $p $m; done; done | xargs -P4 -L1 bash -c 'one $0 $1' | sort -V
echo "== engine tests"; I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; W=$R/clrace3/work
for t in iq_dense_r64 spec_arms spec_kernels iq_p2p_chain_m6 iq_prefill_flow_m6 iq_flow_m6 spec_long iq_m6_step dspark_lazy_commit spec_hunt ram_early iq_long_pace iq_kernarg_check prompt_rest iq_prefill_rollback ram_rollback; do X=(); [ $t = spec_kernels ] && X=($D/mod $W/mods/body_v9 $W/mods/head_v12 $R/clmega/work/mod/m17)
 [ $t = prompt_rest ] && X=($D/rest)
 g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY $I tests/test_$t.cpp $(O $D/obj) -o $D/t/$t -lpthread -ldl 2>&1 | grep -m3 -E " error|undefined"; timeout 300 $D/t/$t "${X[@]}" > $D/t/$t.out 2>&1; echo "test_$t rc=$? $(tail -1 $D/t/$t.out | cut -c1-100)"; done
g=$($D/gate $D/mod/*.hsaco 2>&1); echo "module gate: $(grep -c 'hsaco gate PASS' <<<"$g") pass, $(grep -c 'hsaco gate FAIL' <<<"$g") fail; $(python3 tests/address_halves_check.py $D/mod/*.hsaco | tail -1)"; bash $T/same_staging.sh; echo SHIPDONE
