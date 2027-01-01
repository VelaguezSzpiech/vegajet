#!/bin/bash
# build_c.sh : release build of iq1m/host-cpus (on 746a6dad) into stack1c/. Every object of dec3b whose source reads a file that differs from the commit of clctx/marginf (746a6dad) is compiled anew, the rest is linked. Kernels are those of marginf.
set -e; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$Z/stack1m; B=$T/marginf; D=$Z/stack1c; export TMPDIR=$Z/tmp; cd $S
[ -z "$(git status --porcelain)" ] || { echo "not committed"; exit 1; }
ch=$(git diff --name-only $(cat $B/commit) -- core ops planner models cmake CMakeLists.txt include tools); echo "changed: $ch" | tr '\n' ' '; echo
x=$(grep -vE '^tools/|^core/offload/ram_cache.hpp$|^core/ds41_iq1m_kfd_backend.[ch]pp$|^core/ds41_iq1m_prefill_flow_m6.hpp$' <<<"$ch" || true); [ -z "$x" ] || { echo "other sources than expected: $x"; exit 1; }
rm -rf $D; mkdir -p $D/obj $D/start/inc $D/list; for x in gate mod iq_tile_prefill; do ln -sfn $B/$x $D/$x; done
I="-I$T/gbuild-ship/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"; G="nice taskset -c 0-8,12-20 g++ -std=c++17"; pat=$(sed 's/\./\\./g;s/$/$/' <<<"$ch" | paste -sd'|')
for o in $B/obj/*.o; do n=$(basename $o .o); src=$(ls core/$n.cpp planner/$n.cpp models/$n.cpp tools/$n.cpp ops/$n.cpp 2>/dev/null | head -1 || true)
  if [ $n = iq_tile_prefill ]; then continue; elif [ -z "$src" ]; then echo "no source found, linked: $n"; ln -sfn $o $D/obj/$n.o; elif $G $I -MM $src | tr ' ' '\n' | grep -qE "$pat"; then echo "compile $src"; $G -O3 -DNDEBUG -fopenmp $I -c $src -o $D/obj/$n.o; else ln -sfn $o $D/obj/$n.o; fi; done
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
cp $B/list/rest.a $D/list/rest.a; for o in $(ar t $D/list/rest.a); do [ -L $D/obj/$o ] || [ ! -e $D/obj/$o ] || { echo "in rest.a anew: $o"; (cd $D/obj && ar r ../list/rest.a $o); }; done
tests/spec_start_cut.sh $S $D/start/inc; $G -O1 -fopenmp -fno-access-control -I$D/start/inc $I tests/test_spec_start.cpp $D/obj/ds41_iq1m_kfd_backend.o $D/list/rest.a -lpthread -ldl -o $D/start/run
git rev-parse HEAD > $D/commit; git diff HEAD > $D/diff; cp $D/commit $D/start/commit; echo BUILT $(cat $D/commit) $(du -shL --exclude=mod $D | cut -f1)
