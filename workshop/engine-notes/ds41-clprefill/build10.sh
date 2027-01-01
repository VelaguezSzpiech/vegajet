#!/bin/bash
# draft10/ = iq1m/clprefill-scoreboard (st-slots/): the repaired merge candidate b380ba7b + VJ_SPEC_PACED. Only iq_prefill_decode.o is compiled, the other objects, modules and the gate are clctx's dec3b (links). "build10.sh tests": tests only.
set -e -o pipefail; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/st-slots; C=/srv/dev-bulk/builds/ds41-iq1m-clctx; B=$C/dec3b; D=$T/draft10; export TMPDIR=$T/tmp; mkdir -p $D/obj $D/t $D/start/inc $TMPDIR; cd $S
[ "$(cat $B/commit)" = "$(git rev-parse b380ba7b)" ] && [ ! -s $B/diff ] || { echo "dec3b is no longer the build of b380ba7b"; exit 1; }
[ -z "$(git diff --name-only b380ba7b -- core ops include planner models cmake CMakeLists.txt)" ] || { echo "engine files changed, build all"; exit 1; }
git diff --quiet HEAD || { echo "not committed"; exit 1; }
cp -p $B/obj/hsaco_gate.o $D/obj/; for x in mod gate list; do ln -sfn $B/$x $D/$x; done
I="-I$C/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; O=$(ls $B/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill')
if [ "$1" != tests ]; then g++ -std=c++17 -O3 -DNDEBUG -fopenmp $I -c tools/iq_prefill_decode.cpp -o $D/obj/iq_prefill_decode.o; g++ -o $D/iq $D/obj/iq_prefill_decode.o $O -fopenmp -lpthread -ldl; git rev-parse HEAD > $D/commit; : > $D/diff; echo TOOL BUILT; fi
tests/spec_start_cut.sh $S $D/start/inc; g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$D/start/inc $I tests/test_spec_start.cpp $B/obj/ds41_iq1m_kfd_backend.o $B/list/rest.a -lpthread -ldl -o $D/start/run; cp $D/commit $D/start/commit
for t in test_spec_pass test_spec_long test_spec_arms test_spec_sametext; do
  X=-DVEGAJET_CPU_ONLY; [ $t = test_spec_pass ] && X=-fno-access-control
  g++ -std=c++17 -O1 -fopenmp $X $I tests/$t.cpp $O -o $D/t/$t -lpthread -ldl
  if $D/t/$t > $D/t/$t.log 2>&1; then echo "PASS $t ($(grep -c ^PASS $D/t/$t.log) lines)"; else echo "FAIL $t"; grep -m8 -E '^FAIL|ssert' $D/t/$t.log; fi; done; echo DONE
