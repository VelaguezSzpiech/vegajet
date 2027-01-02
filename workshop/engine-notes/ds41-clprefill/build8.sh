#!/bin/bash
# draft8/ = iq1m/clprefill-sametext-slots (st-slots/): clrace3's slots of two sizes (19f52766) with VJ_SPEC_SAMETEXT and the bit check of arms with other kernels AND other slots.
# Only iq_prefill_decode.o is compiled; the other objects are copies of clrace3's build of 19f52766 (engine files must be the same). "build8.sh try": working tree without a commit.
set -e -o pipefail; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/st-slots; C=/srv/dev-bulk/builds/ds41-iq1m-clrace3; D=$T/draft8; export TMPDIR=$T/tmp
[ -z "$(git -C $S diff --name-only 19f52766 -- core ops include planner models cmake)" ] || { echo "engine files changed, build all"; exit 1; }
[ "$1" = try ] || git -C $S diff --quiet HEAD; mkdir -p $D/obj $D/t; ln -sfn ../draft5/mod $D/mod; ln -sfn ../draft5/gate $D/gate
if [ ! -s $D/obj/from ]; then
  [ "$(git -C $C/slots rev-parse HEAD)" = "$(git -C $S rev-parse 19f52766)" ] && [ -z "$(git -C $C/slots status --porcelain -- core ops include tools)" ] || { echo "clrace3's tree is no longer at 19f52766"; exit 1; }
  for o in $C/obj/*.o; do b=$(basename $o .o); [ $b = iq_prefill_decode ] && continue; for h in $(sed 's/^[^:]*://;s/\\$//' $C/obj/$b.d); do [ ! "$h" -nt $o ] || { echo "$o is older than $h"; exit 1; }; done; cp -p $o $D/obj/; done
  git -C $S rev-parse 19f52766 > $D/obj/from
fi
I="-I$C/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; cd $S
R=$(ls $D/obj/*.o | grep -v iq_prefill_decode)
if [ "$1" = tests ]; then [ "$(git rev-parse HEAD)" = "$(cat $D/commit)" ] && [ ! -s $D/diff ] || { echo "the tool is of another commit"; exit 1; }; else
g++ -std=c++17 -O3 -DNDEBUG -fopenmp $I -c tools/iq_prefill_decode.cpp -o $D/obj/iq_prefill_decode.o
g++ -o $D/iq $D/obj/iq_prefill_decode.o $R -fopenmp -lpthread -ldl
git rev-parse HEAD > $D/commit; git diff > $D/diff; echo TOOL BUILT; fi
rm -f $D/t/rest.a; ar rcs $D/t/rest.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode")
A="-std=c++17 -O1 -g -fsanitize=address,undefined -I. -Iinclude -Itools"
for t in test_spec_sametext test_ram_slots test_ram_two_sizes; do g++ $A tests/$t.cpp -o $D/t/$t -lpthread; done; g++ $A $I -fopenmp tests/test_ram_engine.cpp $D/t/rest.a -o $D/t/test_ram_engine -lpthread -ldl
g++ -std=c++17 -O2 -Itools tests/test_step_sched.cpp -o $D/t/test_step_sched -lpthread
g++ -std=c++17 -O1 -fopenmp -fno-access-control $I tests/test_spec_masks.cpp $D/t/rest.a -lpthread -ldl -o $D/t/test_spec_masks
for t in test_spec_arms test_spec_replay_sides test_spec_long test_spec_hunt; do g++ -std=c++17 -O1 -fopenmp -DVEGAJET_CPU_ONLY $I tests/$t.cpp $R -lpthread -ldl -o $D/t/$t; done
g++ -std=c++17 -O1 -fopenmp -fno-access-control $I tests/test_iq_long_chain.cpp $D/t/rest.a -lpthread -ldl -o $D/t/test_iq_long_chain
for t in test_spec_sametext test_ram_slots test_ram_two_sizes test_ram_engine test_step_sched test_spec_masks test_spec_arms test_spec_replay_sides test_spec_long test_spec_hunt test_iq_long_chain; do env VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=3 OMP_NUM_THREADS=1 setarch -R $D/t/$t $(case $t in test_spec_masks) echo $D/mod;; test_iq_long_chain) echo $D/mod stop;; esac) > $D/t/$t.log 2>&1 && echo "PASS $t" || echo "FAIL $t"; done
O=$D/start; mkdir -p $O/inc; $S/tests/spec_start_cut.sh $S $O/inc; :
g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$O/inc $I -c tests/test_spec_start.cpp -o $O/start.o
rm -f $O/rest.a; ar rcs $O/rest.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|iq_tile_prefill"); g++ -fopenmp $O/start.o $O/rest.a -lpthread -ldl -o $O/run; cp $D/commit $O/commit
python3 tools/iq_sametext_read.py test; echo DONE
