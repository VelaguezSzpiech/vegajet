#!/bin/bash
# engine.sh   gates and engine of this branch into en3k/eng, strict gate on every module of the arm (engine built, not run)
B=/srv/dev-bulk/builds/hy41; export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384" TMPDIR=$B/decode3/en3k; O=$B/decode3/en3k/eng; mkdir -p $O/mod; cd $B/decode3/w-en3k
[ -z "$(git status --porcelain)" ] || { echo "worktree not clean"; exit 1; }; git rev-parse HEAD > $O/COMMIT
cp -L $B/decode3/en3k/all/*.hsaco $B/decode3/en3k/all/SHA256SUMS $O/mod/
OUT=$O /srv/dev/projects/hy41-flash/heavy.sh timeout 1500 tools/hy41_build.sh gates engine || { echo "rc $?"; exit 1; }
g++ -std=c++20 -O1 -w -I. -I$O/cmake/generated -Iinclude tools/hsaco_gate_main.cpp $O/obj/{hsaco_gate,hsaco_bundle,grid_planner,vram_planner,gguf_reader}.o -o $O/hsaco_gate || exit 1
: > $O/gate.log; for f in $O/mod/*.hsaco; do $O/hsaco_gate $f >> $O/gate.log 2>&1 || echo "GATE REFUSES $f"; done; echo "gate: $(grep -c 'gate PASS' $O/gate.log) of $(ls $O/mod/*.hsaco | wc -l) modules pass, commit $(cut -c1-8 $O/COMMIT)"
