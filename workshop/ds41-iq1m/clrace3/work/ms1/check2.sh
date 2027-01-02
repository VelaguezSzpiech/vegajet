#!/bin/bash
# check2.sh : the ram tests that need the engine's objects, on stack1 and (survey) on the base 44921f7f
Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$Z/stack1; D=$Z/stack1g; export TMPDIR=$Z/tmp; cd $S; R="nice taskset -c 0-8,12-20"; I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"
$R g++ -std=c++17 -O1 $I -c core/safetensors_reader.cpp -o $D/t/st.o; O="$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill') $D/t/st.o"
for n in $(grep "^test_ram.*DOES NOT BUILD" $(dirname $0)/check_ms1.log | cut -d' ' -f1); do $R g++ -std=c++17 -O1 -fopenmp $I tests/$n.cpp $O -o $D/t/$n -lpthread -ldl > $D/t/$n.gcc 2>&1 || { echo "$n DOES NOT BUILD: $(grep -m1 -oE 'error.*|undefined.*' $D/t/$n.gcc | cut -c1-160)"; continue; }; timeout 600 $R setarch -R $D/t/$n > $D/t/$n.out 2>&1; echo "$n rc=$? $(tail -1 $D/t/$n.out | cut -c1-140)"; rm -f $D/t/$n; done; rm -f $D/t/st.o; echo CHECK2DONE
