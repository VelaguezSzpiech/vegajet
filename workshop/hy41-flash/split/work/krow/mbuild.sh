#!/bin/bash
# mbuild.sh   engine and gate tool of the merged branch into split9/engm
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"; O=/srv/dev-bulk/builds/hy41/split9/engm; cd /srv/dev-bulk/builds/hy41/split9/wk
[ -z "$(git status --porcelain)" ] || { echo "worktree not clean"; exit 1; }; git rev-parse HEAD > $O/COMMIT
OUT=$O /srv/dev/projects/hy41-flash/heavy.sh timeout 1200 tools/hy41_build.sh gates engine || { echo "rc $?"; exit 1; }
g++ -std=c++20 -O1 -w -I. -I$O/cmake/generated -Iinclude tools/hsaco_gate_main.cpp $O/obj/{hsaco_gate,hsaco_bundle,grid_planner,vram_planner,gguf_reader}.o -o $O/hsaco_gate || exit 1
: > $O/gate.log; for f in $O/mod/*.hsaco; do $O/hsaco_gate $f >> $O/gate.log 2>&1 || echo "GATE REFUSES $f"; done; echo "gate: $(grep -c 'gate PASS' $O/gate.log) of $(ls $O/mod/*.hsaco | wc -l) modules pass, commit $(cut -c1-8 $O/COMMIT)"; echo "rc 0"
