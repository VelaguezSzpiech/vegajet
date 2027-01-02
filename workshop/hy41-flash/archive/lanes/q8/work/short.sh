#!/bin/bash
set -eu
D=/srv/dev-bulk/builds/hy41/q8
export TMPDIR=$D ROCM_PATH=/opt/rocm-6.4.1
cd /srv/dev/projects/hy41-flash/q8/work
case $1 in
hs) ./hs.sh short all vj_hy41_q8_short.hip -ffp-contract=off
if grep -q 'v_fma_mix' "$D/hs/short/all.isa"; then echo 'FAIL contracted Q8 scale'; exit 1; fi
python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_short.hip $D/hs/short/all.hsaco;;
emu) cd ../src
g++ -std=c++20 -O1 -DHY41_EMU -w -I. tools/hy41_q8_short.cpp -o $D/emu/short
$D/emu/short;;
probe) python3 -I gates.py; cd ../src
F="-std=c++20 -O1 -I. -Iinclude -I$D/core/generated -ffunction-sections -fdata-sections -pthread"
g++ $F -c core/hsaco_gate.cpp -o $D/obj/hsaco_gate.o
g++ $F -Wall -Wextra tools/hy41_q8_short.cpp $D/obj/*.o -Wl,--gc-sections -o $D/bin/short;;
--cpu|--gpu) export VJ_VRAM_KERNARG=1; $D/bin/short "$1" /srv/dev-bulk/builds/hy41/kexp/hs/{base/vj_kfd_base,b1/nb8,b1/nb12,b1/nb24}.hsaco $D/hs/short/all.hsaco $D/hs/role/roles.hsaco;;
esac
