#!/bin/bash
# build_f.sh : release build of iq1m/merge-stack1 into stack1g/. Against dec3b only core/offload/ram_cache.hpp and tools/ + tests/ differ: every object whose source reads that header is compiled anew, the rest is linked from dec3b.
set -e; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$Z/stack1; B=$T/dec3b; D=$Z/stack1g; export TMPDIR=$Z/tmp; cd $S
[ -z "$(git status --porcelain)" ] || { echo "not committed"; exit 1; }
x=$(git diff --name-only $(cat $B/commit) -- core ops planner models cmake CMakeLists.txt include | grep -v '^core/offload/ram_cache.hpp$' || true); [ -z "$x" ] || { echo "other sources than dec3b: $x"; exit 1; }
mkdir -p $D/obj $D/start/inc $D/list; for x in gate mod iq_tile_prefill; do ln -sfn $B/$x $D/$x; done
I="-I$T/gbuild-ship/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"; G="nice taskset -c 0-8,12-20 g++ -std=c++17"
for o in $B/obj/*.o; do n=$(basename $o .o); src=$(ls core/$n.cpp planner/$n.cpp models/$n.cpp tools/$n.cpp 2>/dev/null | head -1 || true)
  if [ $n = iq_tile_prefill ]; then continue; elif [ -n "$src" ] && $G $I -MM $src 2>/dev/null | grep -q 'offload/ram_cache.hpp'; then echo "compile $src"; $G -O3 -DNDEBUG -fopenmp $I -c $src -o $D/obj/$n.o; else ln -sfn $o $D/obj/$n.o; fi; done
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
ls -la $B/list | awk 'NR>1{print $5,$9}'; ar t $B/list/rest.a | tr '\n' ' '
cp $B/list/rest.a $D/list/rest.a; for o in $(ar t $D/list/rest.a); do [ -L $D/obj/$o ] || [ ! -e $D/obj/$o ] || { echo "in rest.a anew: $o"; (cd $D/obj && ar r ../list/rest.a $o); }; done
tests/spec_start_cut.sh $S $D/start/inc; $G -O1 -fopenmp -fno-access-control -I$D/start/inc $I tests/test_spec_start.cpp $D/obj/ds41_iq1m_kfd_backend.o $D/list/rest.a -lpthread -ldl -o $D/start/run
git rev-parse HEAD > $D/commit; git diff HEAD > $D/diff; cp $D/commit $D/start/commit; echo; echo BUILT $(cat $D/commit) $(du -shL --exclude=mod $D | cut -f1)
