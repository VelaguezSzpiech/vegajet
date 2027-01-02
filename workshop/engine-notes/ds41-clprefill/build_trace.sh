#!/bin/bash
# build_trace.sh : release build of iq1m/clprefill-trace into trace1/. Base = stack1g (1ac847c0): every object whose source reads a file that differs from 1ac847c0 is compiled anew, the rest is linked. Kernels are those of dec3b.
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; C=/srv/dev-bulk/builds/ds41-iq1m-clctx; B=/srv/dev-bulk/builds/ds41-iq1m-clrace3/stack1g; S=$T/st-trace; D=$T/trace1; export TMPDIR=$T/tmp; cd $S
[ -z "$(git status --porcelain)" ] || { echo "not committed"; exit 1; }; [ "$(cat $B/commit)" = "$(git rev-parse 1ac847c0)" ] && [ ! -s $B/diff ] || { echo "stack1g is not 1ac847c0"; exit 1; }
ch=$(git diff --name-only 1ac847c0 -- core ops planner models cmake CMakeLists.txt include tools); echo "changed: $ch" | tr '\n' ' '; echo; x=$(grep -vE '^tools/|^core/offload/(ram_cache|ram_links|ram_trace|ds41_dspark_drafter).hpp$' <<<"$ch" || true); [ -z "$x" ] || { echo "other sources than expected: $x"; exit 1; }
mkdir -p $D/obj $D/start/inc $D/list; for x in gate mod; do ln -sfn $(realpath $B/$x) $D/$x; done
I="-I$C/gbuild-ship/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"; G="nice -n19 taskset -c 0-8,12-20 g++ -std=c++17"; pat=$(sed 's/\./\\./g;s/$/$/' <<<"$ch" | paste -sd'|')
for o in $B/obj/*.o; do n=$(basename $o .o); src=$(ls core/$n.cpp planner/$n.cpp models/$n.cpp tools/$n.cpp ops/$n.cpp 2>/dev/null | head -1 || true)
  if [ -z "$src" ]; then echo "no source found, linked: $n"; ln -sfn $(realpath $o) $D/obj/$n.o; elif $G $I -MM $src | tr ' ' '\n' | grep -qE "$pat"; then echo "compile $src"; rm -f $D/obj/$n.o; $G -O3 -DNDEBUG -fopenmp $I -c $src -o $D/obj/$n.o; else ln -sfn $(realpath $o) $D/obj/$n.o; fi; done
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
rm -f $D/list/rest.a; ar rcs $D/list/rest.a $(for o in $D/obj/*.o; do case $o in *kfd_runtime.o|*iq_prefill_decode.o|*iq_tile_prefill.o|*kfd_backend.o) ;; *) echo $o;; esac; done)
tests/spec_start_cut.sh $S $D/start/inc; $G -O1 -fopenmp -fno-access-control -I$D/start/inc $I tests/test_spec_start.cpp $D/obj/ds41_iq1m_kfd_backend.o $D/list/rest.a -lpthread -ldl -o $D/start/run
git rev-parse HEAD > $D/commit; git diff HEAD > $D/diff; cp $D/commit $D/start/commit; echo BUILT $(cat $D/commit) $(du -sh $D | cut -f1)
