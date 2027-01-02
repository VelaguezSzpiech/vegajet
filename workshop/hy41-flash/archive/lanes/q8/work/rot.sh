#!/bin/bash
set -eu
D=/srv/dev-bulk/builds/hy41/q8
export TMPDIR=$D
cd /srv/dev/projects/hy41-flash/q8/work
case $1 in
hs) for x in 0 1; do ./hs.sh rot r$x vj_hy41_ffn_in.hip -DVJ_HY_VGPR=48 -DVJ_HY_ROUTER_FIRST=$x -DVJ_HY_NAME=vj_hy41_q8_rot$x; done;;
emu) cd ../src
F='-std=c++20 -O1 -DHY41_EMU -w -I.'
for x in 0 1; do g++ $F -DVJ_HY_ROUTER_FIRST=$x -DVJ_HY_NAME=vj_hy41_q8_rot$x -x c++ -c ops/kernels/vj_hy41_ffn_in.hip -o $D/emu/r$x.o; done
g++ $F tools/hy41_q8_router.cpp $D/emu/r{0,1}.o -o $D/emu/rot
$D/emu/rot;;
probe) python3 -I gates.py; cd ../src
F="-std=c++20 -O1 -I. -Iinclude -I$D/core/generated -ffunction-sections -fdata-sections -pthread"
g++ $F -c core/hsaco_gate.cpp -o $D/obj/hsaco_gate.o
g++ $F -Wall -Wextra tools/hy41_q8_router.cpp $D/obj/*.o -Wl,--gc-sections -o $D/bin/rot;;
--cpu|--gpu) export VJ_VRAM_KERNARG=1; $D/bin/rot "$1" /srv/dev-bulk/builds/hy41/kexp/hs/base/vj_kfd_base.hsaco $D/hs/rot/r{0,1}.hsaco;;
esac
