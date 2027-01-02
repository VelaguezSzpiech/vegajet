#!/bin/bash
# merge_probe.sh build|--cpu|--gpu   old core vj_hy41_index_merge vs new vj_hy41_index_merge_fast.
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
export TMPDIR=$D VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
if [[ ${1:-} == build ]]; then
  python3 -I gates.py
  cd ../src
  F="-std=c++20 -O2 -I. -Iinclude -I$D/core/generated -ffunction-sections -fdata-sections -pthread"
  g++ $F -c core/hsaco_gate.cpp -o "$D/obj/hsaco_gate.o"
  g++ $F -Wall -Wextra tools/hy41_merge_probe.cpp "$D/obj/"*.o -Wl,--gc-sections -o "$D/bin/merge_probe"
  exit
fi
if [[ ${1:-} == --cpu ]]; then
  test "$D/bin/merge_probe" -nt ../src/ops/kernels/hsaco_gates.txt
  test "$D/obj/hsaco_gate.o" -nt "$D/core/generated/hsaco_gates.inc"
  export ROCM_PATH=/opt/rocm-6.4.1
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 64 --src ../src/ops/kernels/vj_hy41_index_merge_fast.hip "$D/hs/merge/vj_hy41_index_merge_fast.hsaco"
fi
exec "$D/bin/merge_probe" "$1" \
  "$D/hs/plain/vj_kfd_base.hsaco" \
  "$D/oldmerge/vj_hy41_stripe_index.hsaco" \
  "$D/hs/merge/vj_hy41_index_merge_fast.hsaco"
