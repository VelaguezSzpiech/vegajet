#!/bin/bash
# build.sh : release build of iq1m/clctx-chatslots into chatslotsf2/. Every object whose source reads a header or is a source that differs from stack1g (1ac847c0) is compiled anew, all others are links into it.
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; S=$T/chatslots; B=$Z/stack1g; D=$T/chatslotsf2; export TMPDIR=/dev/shm/clctx; mkdir -p $TMPDIR; cd $S
[ -z "$(git status --porcelain)" ] || { echo "not committed"; exit 1; }; [ ! -s $B/diff ]; x=$(git diff --name-only $(cat $B/commit) -- core ops planner models cmake CMakeLists.txt include tools); echo "changed against stack1g:" $x; ! grep -E "CMake|\.cl$|\.s$|kernels" <<<"$x" || { echo "a build file or kernel differs"; exit 1; }
I="-I$T/gbuild-ship/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"; G="nice -n19 taskset -c 0-8,12-20 g++ -std=c++17"
mkdir -p $D/obj $D/list $D/start/inc; for n in gate mod; do ln -sfn $(realpath $B/$n) $D/$n; done; cp $B/list/rest.a $D/list/rest.a
for o in $B/obj/*.o; do n=$(basename $o .o); src=$(ls core/$n.cpp planner/$n.cpp models/$n.cpp tools/$n.cpp 2>/dev/null | head -1 || true); new=
  if [ -n "$src" ]; then d=$($G $I -MM $src 2>/dev/null | tr -d '\\' | tr ' ' '\n' | sed "s|^$S/||; s|^\./||"); for y in $x; do ! grep -qxF "$y" <<<"$d" || new=1; done; else echo "no source, linked: $n"; fi
  if [ -n "$new" ]; then echo "compile $src"; $G -O3 -DNDEBUG -fopenmp $I -c $src -o $D/obj/$n.o 2>$TMPDIR/err || { cat $TMPDIR/err; exit 1; }; if ar t $D/list/rest.a | grep -qx $n.o; then echo "in rest.a anew: $n"; (cd $D/obj; ar r ../list/rest.a $n.o); fi; else ln -sfn $(realpath $o) $D/obj/$n.o; fi; done
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl; tests/spec_start_cut.sh $S $D/start/inc; $G -O1 -fopenmp -fno-access-control -I$D/start/inc $I tests/test_spec_start.cpp $D/obj/ds41_iq1m_kfd_backend.o $D/list/rest.a -lpthread -ldl -o $D/start/run 2>/dev/null
git rev-parse HEAD > $D/commit; : > $D/diff; cp $D/commit $D/start/commit; echo BUILT $(cat $D/commit) $(du -sh $D | cut -f1)
