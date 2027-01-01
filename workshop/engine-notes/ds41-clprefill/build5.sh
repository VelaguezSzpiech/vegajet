#!/bin/bash
# draft5/ = draft4/ with 774ffb4f of clrace3 (VJ_SPEC_OPT_M6 is read; lost long switches stop the run): the two objects that include the changed core files are compiled again. draft4 stays as it is, clrace3 links to its mod.
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/pr4; D=$T/draft5; export TMPDIR=$T/tmp
[ "$(git -C $S diff --name-only 87b58f8a HEAD -- core ops include planner models cmake | tr '\n' ' ')" = "core/ds41_iq1m_index_split.hpp core/ds41_iq1m_kfd_backend.cpp core/ds41_iq1m_prefill_engine.hpp " ] || { echo "other engine files changed, build all"; exit 1; }
git -C $S diff --quiet HEAD; mkdir -p $D/obj $D/t $D/list; cp -a $T/draft4/mod $T/draft4/gate $D/; for f in $T/draft4/obj/*.o; do case $f in *iq_prefill_decode.o|*kfd_backend.o) ;; *) cp -a $f $D/obj/;; esac; done
I="-I$T/gbuild-pr2/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; cd $S
g++ -std=c++17 -O3 -DNDEBUG -fopenmp $I -c core/ds41_iq1m_kfd_backend.cpp -o $D/obj/ds41_iq1m_kfd_backend.o & a=$!
g++ -std=c++17 -O3 -DNDEBUG -fopenmp $I -c tools/iq_prefill_decode.cpp -o $D/obj/iq_prefill_decode.o; wait $a
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
git -C $S rev-parse HEAD > $D/commit; git -C $S diff HEAD > $D/diff; (cd $D/mod && for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done) | cmp - $D/mod/SHA256SUMS; echo TOOL BUILT
rm -f $D/list/rest.a; ar rcs $D/list/rest.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode")
for t in test_spec_masks test_iq_long_chain; do g++ -std=c++17 -O1 -fopenmp -fno-access-control $I tests/$t.cpp $D/list/rest.a -lpthread -ldl -o $D/list/$t; done
R=$(ls $D/obj/*.o | grep -v iq_prefill_decode)
for t in test_spec_arms test_spec_kernels test_spec_long test_spec_hunt test_spec_replay_sides test_far_state; do g++ -std=c++17 -O1 -fopenmp -DVEGAJET_CPU_ONLY $I tests/$t.cpp $R -lpthread -ldl -o $D/t/$t; done; echo TESTS BUILT
