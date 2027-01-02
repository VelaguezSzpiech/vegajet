#!/bin/bash
# attn_c2.sh build|--cpu|--gpu   Cycle 2 kBatch=64 probe (b32 vs out_2p vs Cycle-1 vs q8s + engram_kv).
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
  g++ $F -Wall -Wextra tools/hy41_q8_c2_probe.cpp "$D/obj/"*.o -Wl,--gc-sections -o "$D/bin/c2_probe"
  exit
fi

if [[ ${1:-} == --cpu ]]; then
  test "$D/bin/c2_probe" -nt ../src/ops/kernels/hsaco_gates.txt
  test "$D/obj/hsaco_gate.o" -nt "$D/core/generated/hsaco_gates.inc"
  for d in "$D/hs/plain" "$D/hs/plain_heads" "$K/b1" "$D/hs/short" "$D/hs/attn" "$D/hs/b32" "$D/hs/s"; do
    (cd "$d"; while read -r sha size file; do
      test "$(stat -c%s "$file")" = "$size"
      test "$(sha256sum "$file" | cut -d' ' -f1)" = "$sha"
    done < SHA256SUMS)
  done
  export ROCM_PATH=/opt/rocm-6.4.1
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 48 --src ../src/ops/kernels/vj_hy41_q8_b32.hip "$D/hs/b32/b32.hsaco"
fi

exec "$D/bin/c2_probe" "$1" \
  "$D/hs/plain/vj_kfd_base.hsaco" \
  "$D/hs/plain_heads/ref.hsaco" \
  "$K/b1/nb8.hsaco" \
  "$K/b1/nb12.hsaco" \
  "$K/b1/nb24.hsaco" \
  "$D/hs/short/all.hsaco" \
  "$D/hs/attn/attn.hsaco" \
  "$D/hs/b32/b32.hsaco" \
  "$D/hs/s/l8.hsaco" \
  "$D/hs/s/l16.hsaco" \
  "$D/hs/s/m8.hsaco" \
  "$D/hs/s/f4x2.hsaco"
