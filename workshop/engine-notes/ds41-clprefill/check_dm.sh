#!/bin/bash
# CPU checks of iq1m/clprefill-dense-model against staging c687e209 (merge/, list program lv/om with the rule for the joined pair). Result dm1/check.log
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/dm; D=$T/dm1; P0=/srv/dev/projects/ds41-iq1m; cd $T; export TMPDIR=$T/tmp; L=$D/list; A=$((1<<49|1<<45|7<<56)); X=$((1<<63))
run(){ rm -f $L/$2.tsv*; env VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 $6 timeout 300 setarch -R $1 $D/mod $L/$2.tsv $3 $4 $5 > $L/$2.out 2>$L/$2.err || echo "  $2: $(tail -1 $L/$2.err | cut -c1-200)"; }
verdict(){ echo "order $(python3 -I $P0/gate/order_check.py $L/$1.tsv | tail -1 | cut -c1-110) | bounds $(python3 -I $S/tests/bounds_check.py $L/$1.tsv.buf | tail -1 | cut -c1-110)"; }
for p in 1200 262128 1047920; do for m in 1 2 3 4 5 6; do x=$([ $m = 1 ] && echo $((0x2000df597ffa|A)) || echo $((0x20005f5b5ffa|A))); k=$p.$m
 run $T/lv/om $k.staging $p $m $x VJ_X=0; run $L/order $k.off $p $m $x VJ_X=0; run $L/order $k.arm0 $p $m $x VJ_IQ_DENSE_P8=2; run $L/order $k.arm1 $p $m $((x|X)) VJ_IQ_DENSE_P8=2; run $L/order $k.stored $p $m $x VJ_IQ_DENSE_P8=1
 echo "$k: off = staging $(python3 listcmp.py $L/$k.staging.tsv $L/$k.off.tsv) | arm 0 = staging $(python3 listcmp.py $L/$k.staging.tsv $L/$k.arm0.tsv)"
 for v in arm0 arm1 stored; do echo "   $v: $(wc -l < $L/$k.$v.tsv) lines, p8 launches $(grep -c dense_q5k_p8 $L/$k.$v.tsv), $(verdict $k.$v)"; done; done; done
echo "must refuse (switch without the copy):"; run $L/order refuse 1200 6 $((0x20005f5b5ffa|X)) VJ_X=0
echo "== CPU tests"; O=$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); OK=$(echo "$O" | grep -v 'kfd_runtime\|kfd_backend'); cd $S; GI=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml; GG=$P0/cldense/work/t/ggml.o
for t in iq_dense_r64 iq_flow_m6 iq_m6_step iq_prefill_flow_m6 iq_prefill_m6 iq_dense_m6 iq_dense_row1 iq_kernarg_check iq_handover iq_p2p_chain_m6; do [ -e tests/test_$t.cpp ] || { echo "$t: no such test"; continue; }; ok=
 for set in "$OK" "$O"; do g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I. -Itests/iq_dense_host -Iinclude -Itools -I$T/gbuild-dm/generated -I$GI/src -I$GI/include -I/usr/include/libdrm -no-pie tests/test_$t.cpp $set $GG -Wl,--gc-sections -lpthread -ldl -lm -o $D/t/$t 2>$D/t/$t.err && { ok=1; break; }; done
 [ $ok ] || { echo "$t BUILD FAIL $(grep -m1 -E 'error|undefined' $D/t/$t.err | cut -c1-160)"; continue; }
 for e in VJ_X=0 VJ_IQ_DENSE_P8=1 VJ_IQ_DENSE_P8=2; do env $e VJ_FLOW_OPT=none timeout 250 $D/t/$t $D/mod > $D/t/$t.$e.log 2>&1; echo "$t $e rc=$? $(tail -1 $D/t/$t.$e.log | cut -c1-120)"; done; done
cd $T; g++ -std=c++17 -O2 -fopenmp -I$T/gbuild-dm/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm -o $D/t/bounds $S/tests/test_iq_tile_bounds.cpp $O -lpthread -ldl
for e in VJ_X=0 VJ_IQ_DENSE_P8=2; do env $e $D/t/bounds $D/mod > $D/bounds.$e.log 2>&1; echo "prompt tiles $e rc=$? $(grep -cE FAIL $D/bounds.$e.log) FAIL, $(grep -E PASS $D/bounds.$e.log | tail -1 | cut -c1-200)"; done
echo DONE
