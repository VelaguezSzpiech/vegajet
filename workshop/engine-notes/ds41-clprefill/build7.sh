#!/bin/bash
# draft7/ = draft6/ with VJ_SPEC_SAMETEXT: only iq_prefill_decode.o is compiled again; modules and gate are links to draft5. "build7.sh try" builds the working tree without a commit.
set -e -o pipefail; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/pr4; D=$T/draft7; export TMPDIR=$T/tmp
[ -z "$(git -C $S diff --name-only 489ec668 -- core ops include planner models cmake)" ] || { echo "engine files changed, build all"; exit 1; }
[ "$1" = try ] || git -C $S diff --quiet HEAD; mkdir -p $D/obj $D/t; ln -sfn ../draft5/mod $D/mod; ln -sfn ../draft5/gate $D/gate
I="-I$T/gbuild-pr2/generated -I. -Iinclude -Itools -I/usr/include/libdrm"; cd $S
g++ -std=c++17 -O3 -DNDEBUG -fopenmp $I -c tools/iq_prefill_decode.cpp -o $D/obj/iq_prefill_decode.o
R=$(ls $T/draft5/obj/*.o | grep -v iq_prefill_decode)
for f in $R; do ln -sfn ../../draft5/obj/$(basename $f) $D/obj/; done
g++ -o $D/iq $D/obj/iq_prefill_decode.o $R -fopenmp -lpthread -ldl
git rev-parse HEAD > $D/commit; [ "$1" = try ] && echo "with changes" >> $D/commit; echo TOOL BUILT
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -I. -Iinclude -Itools tests/test_spec_sametext.cpp -o $D/t/test_spec_sametext
g++ -std=c++17 -O2 -Itools tests/test_step_sched.cpp -o $D/t/test_step_sched -lpthread
g++ -std=c++17 -O1 -fopenmp -fno-access-control $I tests/test_spec_masks.cpp $T/draft5/list/rest.a -lpthread -ldl -o $D/t/test_spec_masks
for t in test_spec_arms test_spec_replay_sides test_spec_long test_spec_hunt; do g++ -std=c++17 -O1 -fopenmp -DVEGAJET_CPU_ONLY $I tests/$t.cpp $R -lpthread -ldl -o $D/t/$t; done
for t in test_spec_sametext test_step_sched test_spec_masks test_spec_arms test_spec_replay_sides test_spec_long test_spec_hunt; do env VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=3 OMP_NUM_THREADS=1 setarch -R $D/t/$t $([ $t = test_spec_masks ] && echo $D/mod) > $D/t/$t.log 2>&1 && echo "PASS $t" || echo "FAIL $t"; done
python3 tools/iq_sametext_read.py test; echo DONE
