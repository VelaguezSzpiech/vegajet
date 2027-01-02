#!/bin/bash
# build_start.sh BUILD : start/run = tests/test_spec_start.cpp with the core objects of BUILD (default draft5), whose tool source must be the one in pr4
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/pr4; D=${1:-$T/draft5}; O=$T/start; export TMPDIR=$T/tmp
git -C $S diff --quiet $(cat $D/commit) -- core ops include planner models cmake tools || { echo "source differs from the build"; exit 1; }
$S/tests/spec_start_cut.sh $S $O/inc; cd $S
g++ -std=c++17 -O1 -fopenmp -fno-access-control -I$O/inc -I$T/gbuild-pr2/generated -I. -Iinclude -Itools -I/usr/include/libdrm -c tests/test_spec_start.cpp -o $O/start.o
rm -f $O/rest.a; ar rcs $O/rest.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|iq_tile_prefill"); g++ -fopenmp $O/start.o $O/rest.a -lpthread -ldl -o $O/run; cat $D/commit > $O/commit; echo BUILT
