#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
export TMPDIR=$D ROCM_PATH=/opt/rocm-6.4.1
./hs.sh role roles vj_hy41_q8_roles.hip -ffp-contract=off
if grep -q 'v_fma_mix' "$D/hs/role/roles.isa"; then echo 'FAIL contracted Q8 scale'; exit 1; fi
./hs.sh role heads vj_hy41_q8_heads.hip -ffp-contract=off
python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_role.hiph $D/hs/role/*.hsaco
./heads.sh emu
cd ../src
g++ -std=c++20 -O1 -DHY41_EMU -w -I. tests/test_hy41_q8_role.cpp -o $D/emu/role
$D/emu/role
