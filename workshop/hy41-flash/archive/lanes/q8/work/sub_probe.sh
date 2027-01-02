#!/bin/bash
# sub_probe.sh build|--cpu|--gpu   one-card alternating probe for 32-row sub-tile q8s kernels.
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
export TMPDIR=$D VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
if [[ ${1:-} == build ]]; then
  python3 -I gates.py
  cd ../src
  F="-std=c++20 -O2 -I. -Iinclude -I$D/core/generated -ffunction-sections -fdata-sections -pthread"
  g++ $F -c core/hsaco_gate.cpp -o "$D/obj/hsaco_gate.o"
  g++ $F -Wall -Wextra tools/hy41_q8s_sub_probe.cpp "$D/obj/"*.o -Wl,--gc-sections -o "$D/bin/sub_probe"
  exit
fi
if [[ ${1:-} == --cpu ]]; then
  test "$D/bin/sub_probe" -nt ../src/ops/kernels/hsaco_gates.txt
  test "$D/obj/hsaco_gate.o" -nt "$D/core/generated/hsaco_gates.inc"
  for d in "$D/hs/plain" "$D/hs/q8s_attn" "$D/hs/sub"; do
    (cd "$d"; while read -r sha size file; do
      test "$(stat -c%s "$file")" = "$size"
      test "$(sha256sum "$file" | cut -d' ' -f1)" = "$sha"
    done < SHA256SUMS)
  done
  export ROCM_PATH=/opt/rocm-6.4.1
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8s_sub.hip "$D/hs/sub/vj_hy41_q8s_sub.hsaco"
fi
exec "$D/bin/sub_probe" "$1" \
  "$D/hs/plain/vj_kfd_base.hsaco" \
  "$D/hs/q8s_attn/q8s_attn.hsaco" \
  "$D/hs/sub/vj_hy41_q8s_sub.hsaco"
