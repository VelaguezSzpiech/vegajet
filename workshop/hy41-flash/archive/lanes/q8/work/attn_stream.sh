#!/bin/bash
# attn_stream.sh build|--cpu|--gpu   Unified alternating attention-matrix stream probe (VRAM code + VRAM kernarg).
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
K=/srv/dev-bulk/builds/hy41/kexp/hs
export TMPDIR=$D VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1

if [[ ${1:-} == build ]]; then
  python3 -I gates.py
  cd ../src
  F="-std=c++20 -O2 -I. -Iinclude -I$D/core/generated -ffunction-sections -fdata-sections -pthread"
  g++ $F -c core/hsaco_gate.cpp -o "$D/obj/hsaco_gate.o"
  g++ $F -Wall -Wextra tools/hy41_q8_attn_probe.cpp "$D/obj/"*.o -Wl,--gc-sections -o "$D/bin/attn_probe"
  exit
fi

if [[ ${1:-} == --cpu ]]; then
  test "$D/bin/attn_probe" -nt ../src/ops/kernels/hsaco_gates.txt
  test "$D/obj/hsaco_gate.o" -nt "$D/core/generated/hsaco_gates.inc"
  for d in "$D/hs/plain" "$D/hs/plain_heads" "$D/hs/role" "$K/b1" "$D/hs/short" "$D/hs/qk" "$D/hs/attn"; do
    (cd "$d"; while read -r sha size file; do
      test "$(stat -c%s "$file")" = "$size"
      test "$(sha256sum "$file" | cut -d' ' -f1)" = "$sha"
    done < SHA256SUMS)
  done
  export ROCM_PATH=/opt/rocm-6.4.1
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_attn.hip "$D/hs/attn/attn.hsaco"
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_short.hip "$D/hs/short/all.hsaco"
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_qk.hiph "$D/hs/qk/qk.hsaco"
fi

exec "$D/bin/attn_probe" "$1" \
  "$D/hs/plain/vj_kfd_base.hsaco" \
  "$D/hs/plain_heads/ref.hsaco" \
  "$D/hs/role/heads.hsaco" \
  "$K/b1/nb8.hsaco" \
  "$K/b1/nb12.hsaco" \
  "$K/b1/nb24.hsaco" \
  "$D/hs/short/all.hsaco" \
  "$D/hs/qk/qk.hsaco" \
  "$D/hs/attn/attn.hsaco"
