#!/bin/bash
# all CPU checks of overnight/staging-prompt against its base ec6cc013; no card. Result: m1/check.log
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/merge; D=$T/m2; P0=/srv/dev/projects/ds41-iq1m; cd $T; export TMPDIR=$T/tmp; GI=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml; GG=$P0/cldense/work/t/ggml.o
echo "== file check"; (cd $D/mods && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet && echo "PASS files $(wc -l < SHA256SUMS)")
for r in clprefill/work/pre48 clctx/work/mod/u4; do d=$P0/$r; [ -d $d/mod ] && d=$d/mod; a=0; for f in $d/vj_*.hsaco; do n=$(basename $f); [ -e $D/mods/$n ] || { echo "only in $r: $n"; continue; }; cmp -s $f $D/mods/$n && a=$((a+1)) || echo "differs from $r: $n"; done; echo "same as $r: $a"; done
echo "== decode launch lists, base ec6cc013 against merge"
run(){ rm -f $1/$2.$3.$4.tsv*; VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 timeout 300 $1/order $D/mods $1/$2.$3.$4.tsv $2 $3 $5 > $1/$2.$3.$4.out 2>$1/$2.$3.$4.err; }
A=$((1<<49|1<<45|7<<56))
for p in 1200 12498 262128 1047920; do for m in 1 6; do k=$([ $m = 1 ] && echo $((0x5f597ffe)) || echo $((0x5f5b5ffe)))
 for v in zero plain live long; do case $v in zero) x=0;; live) x=$([ $m = 1 ] && echo $((0x2000df597ffa)) || echo $((0x20005f5b5ffa)));; plain) x=$k;; long) [ $p -lt 32768 ] && continue; x=$((k|A));; esac
  run $T/m1/base/list $p $m $v $x; run $D/list $p $m $v $x; f=$p.$m.$v.tsv; [ -s $D/list/$f ] || { echo "$p rows $m $v: NO LIST in merge, base $([ -s $T/m1/base/list/$f ] && echo has one || echo has none too): $(tail -1 $D/list/$p.$m.$v.err | cut -c1-140)"; continue; }
  echo "$p rows $m $v: $(wc -l < $D/list/$f) lines | list $(python3 listcmp.py $T/m1/base/list/$f $D/list/$f) | $(python3 -I $S/tests/same_math.py $T/m1/base/list/$f.buf $D/list/$f.buf | tail -1) | order $(python3 -I $P0/gate/order_check.py $D/list/$f | tail -1 | cut -c1-110) | lost $(python3 -I $S/tests/lost_check.py $D/list/$f | tail -1 | cut -c1-110) | bounds $(python3 -I $S/tests/bounds_check.py $D/list/$f.buf $T/m1/base/list/$f.buf 2>&1 | tail -1 | cut -c1-110) | recorder $(grep -c RECORDER $D/list/$p.$m.$v.err)"; done; done; done
echo "must fail:"; python3 listcmp.py $D/list/1200.1.plain.tsv $D/list/1200.6.plain.tsv; python3 -I $S/tests/same_math.py $D/list/1200.1.plain.tsv.buf $D/list/1200.6.plain.tsv.buf | tail -1 | cut -c1-120
echo "== CPU tests of both sides"; O=$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); OK=$(echo "$O" | grep -v 'kfd_runtime\|kfd_backend'); cd $S
for t in ${TESTS:-iq_flow_m6 iq_p2p_chain_m6 iq_m6_step iq_prefill_flow_m6 iq_prefill_m6 iq_index_m6 iq_index_batch iq_csa_m6 iq_head_row1 iq_gu_row1_q1 iq_bf16_m6 iq_dense_m6 iq_dense_row1 iq_g2_verdict iq_long_pace iq_kernarg_check iq_ffn_fence iq_handover prompt_rest}; do ok=
 for set in "$OK" "$O"; do g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I. -Itests/iq_dense_host -Iinclude -Itools -I$T/gbuild-m/generated -I$GI/src -I$GI/include -I/usr/include/libdrm -no-pie tests/test_$t.cpp $set $GG -Wl,--gc-sections -lpthread -ldl -lm -o $D/t/$t 2>$D/t/$t.err && { ok=1; break; }; done
 [ $ok ] || { echo "$t BUILD FAIL $(grep -m1 -E 'error|undefined' $D/t/$t.err | cut -c1-160)"; continue; }
 for o in none 0x1ffffff; do VJ_FLOW_OPT=$o timeout 250 $D/t/$t $D/mods > $D/t/$t.$o.log 2>&1; echo "$t switches $o rc=$? $(tail -1 $D/t/$t.$o.log | cut -c1-120)"; done; done
cd $T; echo "== tiles"
g++ -std=c++17 -O2 -fopenmp -I$T/gbuild-m/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm -o $D/t/bounds $S/tests/test_iq_tile_bounds.cpp $O -lpthread -ldl
$D/t/bounds $D/mods > $D/bounds.log 2>&1; echo "bounds rc=$?"; grep -E "PASS|FAIL" $D/bounds.log | tail -5 | cut -c1-300
rm -f $D/order/p1200-*.tsv; VJ_ORDER_DUMP=$D/order/p1200 $D/t/bounds $D/mods > $D/dump.log 2>&1; echo "dump rc=$?"; python3 $D/order48.py > $D/order.log 2>&1; echo "order rc=$?"; tail -15 $D/order.log | cut -c1-160
python3 $D/race48.py $D/order/p1200-cedhand.tsv | grep -v "^  "; python3 $D/lost48.py $D/order/p1200-cedhand.tsv | tail -2
echo DONE
