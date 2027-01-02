#!/bin/bash
# merged_real.sh   real build of the merged program and of the release prefill engine of this tree (for its cache numbers) into prefill/merged/real. CPU only, starts nothing on a card.
set -euo pipefail; R=/srv/dev/projects/hy41-flash; S=$R/prefill/src-draft; M=/srv/dev-bulk/builds/hy41/prefill/merged; O=$M/real; C=/srv/dev-bulk/builds/hy41/decode3/climb8; H=$R/heavy.sh; W=$R/prefill/work
[ -z "$(git -C $S status --porcelain)" ] || { echo "tree has changes that are not committed"; exit 3; }
mkdir -p $O/obj $O/mod $O/pmod $O/rmod $M/tmp; export TMPDIR=$M/tmp; cd $S; $H cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
F="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
$H $F -DHY41_WITH_PROMPT -c tools/hy41_engine.cpp -o $O/obj/merged.o; $H $F -c tools/hy41_prompt.cpp -o $O/obj/prompt.o; $H $F "-DVJ_DECODE_CODE=\"$(python3 -B $W/decode_stamp.py $S)\"" -c tools/hy41_prefill_engine.cpp -o $O/obj/release.o
core=(); for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $H $F -c core/$f.cpp -o $O/obj/$f.o; core+=($O/obj/$f.o); done
g++ -o $O/hy41_merged $O/obj/merged.o $O/obj/prompt.o "${core[@]}" -lpthread -ldl; g++ -o $O/hy41_prefill_engine $O/obj/release.o "${core[@]}" -lpthread -ldl
! strings $O/hy41_merged | grep -q PLANTED || { echo "planted errors are in the real program"; exit 3; }
cp -Lf $C/mod/* $O/mod/; cp -f $C/{one-base,k-attn,k-en3,k-walk,k-en3-rt,k-exp,k-one}.txt $O/; cp -f $M/pmod/*.hsaco $O/pmod/; cp -f $M/rmod/*.hsaco $O/rmod/
for d in mod pmod rmod; do (cd $O/$d; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS); done; cp $M/long{256,512,1000,1900}.i32 $O/
(cd $O && sha256sum hy41_merged hy41_prefill_engine *.txt *.i32 mod/*.hsaco pmod/*.hsaco rmod/*.hsaco > SHA256SUMS.all); git -C $S rev-parse HEAD > $O/COMMIT; sha256sum $O/hy41_merged; echo BUILT
