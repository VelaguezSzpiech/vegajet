#!/bin/bash
# index_probe.sh build|--cpu|--gpu   old core vj_hy41_step vs new q8 index fast module.
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
export TMPDIR=$D VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
if [[ ${1:-} == build ]]; then
  python3 -I gates.py
  cd ../src
  F="-std=c++20 -O2 -I. -Iinclude -I$D/core/generated -ffunction-sections -fdata-sections -pthread"
  g++ $F -c core/hsaco_gate.cpp -o "$D/obj/hsaco_gate.o"
  g++ $F -Wall -Wextra tools/hy41_index_probe.cpp "$D/obj/"*.o -Wl,--gc-sections -o "$D/bin/index_probe"
  exit
fi
exec "$D/bin/index_probe" "$1" \
  /srv/dev/projects/hy41-flash/q8/oldfast/vj_hy41_step.hsaco \
  "$D/hs/idxfast/vj_hy41_index_fast.hsaco"
