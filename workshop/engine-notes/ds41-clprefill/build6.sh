#!/bin/bash
# draft6/ = draft5/ with the scheduler values in the step lines: only iq_prefill_decode.o is compiled again; modules and gate are links to draft5.
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/pr4; D=$T/draft6; export TMPDIR=$T/tmp
[ -z "$(git -C $S diff --name-only 489ec668 HEAD -- core ops include planner models cmake)" ] || { echo "engine files changed, build all"; exit 1; }
git -C $S diff --quiet HEAD; mkdir -p $D/obj $D/t; ln -sfn ../draft5/mod $D/mod; ln -sfn ../draft5/gate $D/gate
I="-I$T/gbuild-pr2/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; cd $S
g++ -std=c++17 -O3 -DNDEBUG -fopenmp $I -c tools/iq_prefill_decode.cpp -o $D/obj/iq_prefill_decode.o
R=$(ls $T/draft5/obj/*.o | grep -v iq_prefill_decode)
g++ -o $D/iq $D/obj/iq_prefill_decode.o $R -fopenmp -lpthread -ldl
git rev-parse HEAD > $D/commit; echo TOOL BUILT
g++ -std=c++17 -O2 -Itools tests/test_step_sched.cpp -o $D/t/test_step_sched -lpthread
for t in test_spec_arms test_spec_replay_sides test_spec_long; do g++ -std=c++17 -O1 -fopenmp -DVEGAJET_CPU_ONLY $I tests/$t.cpp $R -lpthread -ldl -o $D/t/$t; done
for t in $D/t/*; do $t > $t.log 2>&1 && echo "PASS $(basename $t)" || echo "FAIL $(basename $t)"; done; echo DONE
