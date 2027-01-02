#!/bin/bash
# build.sh : release build of iq1m/spec-words (42f812a1 + print switch) into words1/, on the objects and kernels of clctx/merge4f (42f812a1); then test_spec_pass, once right and once with a planted fault.
set -e; Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$Z/words; B=$T/merge4f; D=$Z/words1; export TMPDIR=$Z/tmp; mkdir -p $TMPDIR; cd $S
[ -z "$(git status --porcelain)" ] && [ "$(cat $B/commit)" = "$(git rev-parse 42f812a1)" ] && [ ! -s $B/diff ] || { echo "not committed, or another base"; exit 1; }
ch=$(git diff --name-only $(cat $B/commit)); echo "changed: $ch" | tr '\n' ' '; echo; [ "$ch" = $'tests/test_spec_pass.cpp\ntools/iq_spec_decode.hpp' ]
rm -rf $D; mkdir -p $D/obj $D/start/inc $D/t; for x in gate mod; do ln -sfn $(realpath $B/$x) $D/$x; done
I="-I$T/gbuild-ship/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"; G="nice -n19 taskset -c 0-8,12-20 g++ -std=c++17"
for o in $B/obj/*.o; do ln -sfn $(realpath $o) $D/obj/; done
users=$(grep -l iq_spec_decode.hpp core/*.cpp planner/*.cpp models/*.cpp tools/*.cpp ops/*.cpp 2>/dev/null || true); echo "read the header: $users"
rm $D/obj/iq_prefill_decode.o; $G -O3 -DNDEBUG -fopenmp $I -c tools/iq_prefill_decode.cpp -o $D/obj/iq_prefill_decode.o
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
tests/spec_start_cut.sh $S $D/start/inc; $G -O1 -fopenmp -fno-access-control -I$D/start/inc $I tests/test_spec_start.cpp $B/obj/ds41_iq1m_kfd_backend.o $B/list/rest.a -lpthread -ldl -o $D/start/run
git rev-parse HEAD > $D/commit; : > $D/diff; cp $D/commit $D/start/commit; echo BUILT $(cat $D/commit)
O=$(ls $D/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); J="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -Itests -I/usr/include/libdrm"
t(){ $G -O1 -fopenmp -w -fno-access-control $2 $J tests/test_spec_pass.cpp $O -lpthread -ldl -o $D/t/$1; rc=0; nice taskset -c 0-8,12-20 timeout 900 setarch -R $D/t/$1 > $D/t/$1.out 2>&1 || rc=$?; echo "$1 rc=$rc $(grep -aiE 'FAIL' $D/t/$1.out | head -3 | cut -c1-200) $(tail -n 1 $D/t/$1.out)"; rm -f $D/t/$1; }
t right ""
m=$TMPDIR/mut; rm -rf $m; mkdir -p $m/tools; sed 's/for (const int32_t id:r.ids) line+=" "+std::to_string(id);/for (size_t i=1;i<r.ids.size();i++) line+=" "+std::to_string(r.ids[i]);/' tools/iq_spec_decode.hpp > $m/tools/iq_spec_decode.hpp; cmp -s $m/tools/iq_spec_decode.hpp tools/iq_spec_decode.hpp && { echo "no fault planted"; exit 1; }
for f in tools/*; do n=$(basename $f); [ -e $m/tools/$n ] || ln -s $S/$f $m/tools/$n; done; J="-I$m $J"; t fault "-I$m" || true; rm -rf $m; echo DONE
