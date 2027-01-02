#!/bin/bash
set -eu
D=/srv/dev-bulk/builds/hy41/q8
export TMPDIR=$D
cd /srv/dev/projects/hy41-flash/q8/work
case $1 in
hs) ./hs.sh heads h vj_hy41_q8_heads.hip -ffp-contract=off
export ROCM_PATH=/opt/rocm-6.4.1
python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_heads.hip $D/hs/heads/h.hsaco;;
emu) cd ../src
g++ -std=c++20 -O1 -DHY41_EMU -w -ffp-contract=off -I. tools/hy41_q8_heads.cpp -o $D/emu/heads
$D/emu/heads;;
probe) python3 -I gates.py; cd ../src
F="-std=c++20 -O1 -I. -Iinclude -I$D/core/generated -ffunction-sections -fdata-sections -pthread"
g++ $F -c core/hsaco_gate.cpp -o $D/oldobjs/hsaco_gate.o
g++ $F -Wall -Wextra tools/hy41_q8_heads.cpp $D/oldobjs/*.o -Wl,--gc-sections -o $D/bin/heads;;
--cpu|--gpu) export VJ_VRAM_KERNARG=1; $D/bin/heads "$1" $D/hs/plain/vj_kfd_base.hsaco $D/hs/plain_heads/ref.hsaco $D/hs/heads/h.hsaco;;
esac
