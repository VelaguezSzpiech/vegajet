#!/bin/bash
# check_dr.sh tests|lists : CPU checks of draft1/
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; D=$T/draft1; R=/srv/dev/projects/ds41-iq1m; W=$R/clrace3/work; cd $T/dr; export TMPDIR=$T/tmp
I="-I$T/gbuild-dr/generated -I. -Iinclude -Itools -I/usr/include/libdrm"
if [ $1 = tests ]; then
O=$(ls $D/obj/*.o | grep -v iq_prefill_decode)
for t in test_iq_dense_r64 test_spec_arms test_spec_kernels test_iq_p2p_chain_m6 test_iq_prefill_flow_m6 test_iq_flow_m6 test_spec_long test_iq_m6_step test_dspark_lazy_commit test_spec_hunt test_ram_early test_iq_module_check test_iq_long_pace; do [ -f tests/$t.cpp ] || { echo "$t absent"; continue; }; rm -f $D/t/$t; A=()
[ $t = test_spec_kernels ] && A=($D/mod $W/mods/body_v9 $W/mods/head_v12 $R/clmega/work/mod/m17)
c=-DVEGAJET_CPU_ONLY; g++ -std=c++17 -O2 -fopenmp $c $I tests/$t.cpp $O -o $D/t/$t -lpthread -ldl 2>&1 | grep -m5 -E "error|undefined"; timeout 300 $D/t/$t "${A[@]}" > $D/t/$t.out 2>&1; echo "$t rc=$? $(tail -1 $D/t/$t.out | cut -c1-160)"; done; exit; fi
mk(){ (cd $1; mkdir -p $2; g++ -std=c++17 -O1 -g -fopenmp $3 -c core/ds41_iq1m_kfd_backend.cpp -o $2/backend.o & (cd $1; g++ -std=c++17 -O1 -g -fopenmp -fno-access-control $3 -c tests/test_iq_step_list.cpp -o $2/test.o) & wait
 rm -f $2/rest.a; ar rcs $2/rest.a $(ls $4/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|kfd_backend"); g++ -fopenmp $2/test.o $2/backend.o $2/rest.a -lpthread -ldl -o $2/list) 2>&1 | grep -E "error|undefined"; }
B=$T/gbuild-drb; if [ ! -s $B/generated/hsaco_gates.inc ]; then cmake -S $T/drb -B $B -DVEGAJET_CPU_ONLY=ON > $D/cmakeb.log 2>&1; cmake --build $B -j2 --target vj_hsaco_gate >> $D/cmakeb.log 2>&1; fi
mkdir -p $D/objb; F="bpe_tokenizer ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
[ -s $D/lb/list ] || { cd $T/drb; for f in $F; do echo $f; done | xargs -P2 -I{} g++ -std=c++17 -O1 -DNDEBUG -fopenmp -I$B/generated -I. -Iinclude -Itools -I/usr/include/libdrm -c core/{}.cpp -o $D/objb/{}.o; mk $T/drb $D/lb "-I$B/generated -I. -Iinclude -Itools -I/usr/include/libdrm" $D/objb; }
mk $T/dr $D/ln "$I" $D/obj; cd $T/dr
l(){ # NAME BINARY POS ROWS MASK [ENV...]
 local n=$1 b=$2 p=$3 m=$4 x=$5; shift 5; local f=$D/ll/$n.tsv; mkdir -p $D/ll; rm -f $f*; env "$@" VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 OMP_NUM_THREADS=1 timeout 60 setarch -R $b $M $f $p $m $x > $f.out 2>$f.err || echo "$n FAILED rc $(tail -1 $f.err | cut -c1-200)"; }
chk(){ local f=$D/ll/$1.tsv; echo "  order $(python3 -I $R/gate/order_check.py $f 2>&1 | tail -1 | cut -c1-90) | lost $(python3 -I tests/lost_check.py $f 2>&1 | tail -1 | cut -c1-90) | bounds $(python3 -I tests/bounds_check.py $f.buf 2>&1 | tail -1 | cut -c1-110)"; }
P8=$((1<<63)); CR=$((1<<53)); for p in 1200 12480 262200 1047920; do for m in 1 2 3 4 5 6; do o=$([ $m = 1 ] && echo $((0x2000df597ffa)) || echo $((0x20005f5b5ffa))); nw=$((o|P8)); { [ $m -gt 1 ] && [ $m -lt 6 -o $p -ge 262144 ]; } && nw=$((nw|CR)); k=$p.$m
M=$W/mod/m17u l $k.base $D/lb/list $p $m $o; M=$D/mod; l $k.old $D/ln/list $p $m $o; l $k.new $D/ln/list $p $m $nw VJ_IQ_DENSE_P8=3
l $k.newflip $D/ln/list $p $m $nw VJ_IQ_DENSE_P8=3 VJ_FLIP=$o; l $k.newkeep $D/ln/list $p $m $nw VJ_IQ_DENSE_P8=3 VJ_FLIP=$nw VJ_FLIP_KEEP=1
l $k.oldflip $D/ln/list $p $m $o VJ_IQ_DENSE_P8=3 VJ_FLIP=$nw VJ_FLIP_FORM=0; l $k.oldkeep $D/ln/list $p $m $o VJ_IQ_DENSE_P8=3 VJ_FLIP=$o VJ_FLIP_KEEP=1 VJ_FLIP_FORM=0
c(){ python3 $T/listcmp.py $D/ll/$k.$1.tsv $D/ll/$k.$2.tsv 2>&1 | tail -1 | cut -c1-60; }
sm(){ python3 -I tests/same_math.py $D/ll/$k.$1.tsv.buf $D/ll/$k.$2.tsv.buf 2>&1 | tail -1 | cut -c1-100; }
echo "$k today = draft lane: $(c base old), launches $(sm base old) | today after new arm: $(c oldkeep oldflip) | new after today: $(c newkeep newflip) | new has $(grep -c p8_ $D/ll/$k.new.tsv) p8 and $(grep -c csa_rows $D/ll/$k.new.tsv) csarows launches, today $(grep -c 'p8_\|csa_rows' $D/ll/$k.oldflip.tsv)"; chk $k.new; done; done; echo LISTSDONE
