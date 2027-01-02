#!/bin/bash
# merged_again.sh   after a change of the decode stand-in only: compile it, link the test programs again, all checks. CPU only
cd /srv/dev/projects/hy41-flash/prefill/src-draft; V=/srv/dev-bulk/builds/hy41/prefill/order; M=/srv/dev-bulk/builds/hy41/prefill/merged; export TMPDIR=$M/tmp
git diff --quiet $(cat $M/real/COMMIT) HEAD -- core tools ops || { echo "the program itself changed: merged_full.sh"; exit 3; }
../../heavy.sh g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$M/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $V/kfd.o && bash $V/link.sh && g++ $V/merged_p.o $V/prompt_p.o $V/hsaco_gate.o $V/grid_planner.o /srv/dev-bulk/builds/hy41/prefill/lists/after/gguf.o $V/kfd.o -lpthread -ldl -o $V/merged_plants && ../work/merged_checks.sh; echo "FULL rc=$?"
