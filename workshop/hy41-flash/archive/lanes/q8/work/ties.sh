#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/q8/src
export OUT=/srv/dev-bulk/builds/hy41/q8/ties TMPDIR=/srv/dev-bulk/builds/hy41/q8
mkdir -p $OUT/emu
# Use the FFN tests and all other objects unchanged. Only the ffn_in object
# is rebuilt with the dispatch permutation.
if ! test -s $OUT/emu/test.o; then bash tools/hy41_ffn_build.sh emu; fi
g++ -std=c++20 -O2 -w -DHY41_EMU -I. -DVJ_HY_VGPR=48 -DVJ_HY_ROUTER_FIRST=1 -x c++ -c ops/kernels/vj_hy41_ffn_in.hip -o $OUT/emu/ffn_in.o
g++ -o $OUT/rotated $OUT/emu/*.o
$OUT/rotated 99
