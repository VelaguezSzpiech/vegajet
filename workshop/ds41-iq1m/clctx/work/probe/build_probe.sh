#!/bin/bash
# small build of iq1m/clctx-probe into probeb/: only tools/iq_prefill_decode is compiled, everything else is linked from dec3b/ (core, ops, planner, models, cmake are the same as in its commit, checked)
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$T/probe; B=$T/dec3b; D=$T/probeb; mkdir -p $D/obj $D/start/inc $D/t; export TMPDIR=$T/tmp; cd $S
git diff --quiet $(cat $B/commit) -- core ops planner models cmake CMakeLists.txt include || { echo "not the sources of dec3b"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "not committed"; exit 1; }
for x in gate list mod iq_tile_prefill; do ln -sfn $B/$x $D/$x; done; for o in $B/obj/*.o; do [ $(basename $o) = iq_prefill_decode.o ] || ln -sfn $o $D/obj/$(basename $o); done
I="-I$T/gbuild-ship/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
g++ -std=c++17 -O3 -DNDEBUG -fopenmp $I -c tools/iq_prefill_decode.cpp -o $D/obj/iq_prefill_decode.o; g++ -o $D/iq $(ls $D/obj/*.o | grep -v iq_tile_prefill) -fopenmp -lpthread -ldl
tests/spec_start_cut.sh $S $D/start/inc; g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$D/start/inc $I tests/test_spec_start.cpp $D/obj/ds41_iq1m_kfd_backend.o $D/list/rest.a -lpthread -ldl -o $D/start/run
git rev-parse HEAD > $D/commit; git diff HEAD > $D/diff; cp $D/commit $D/start/commit; echo BUILT $(cat $D/commit) $(du -sh $D | cut -f1)
