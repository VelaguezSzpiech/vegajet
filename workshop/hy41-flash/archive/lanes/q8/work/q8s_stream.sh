#!/bin/bash
# q8s_stream.sh build|--cpu|--gpu   Cycle 3 alternating kBatch=64 probe (complete drop-in q8s attention + engram + dense0).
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
  g++ $F -Wall -Wextra tools/hy41_q8s_stream_probe.cpp "$D/obj/"*.o -Wl,--gc-sections -o "$D/bin/q8s_stream_probe"
  exit
fi

if [[ ${1:-} == --cpu ]]; then
  test "$D/bin/q8s_stream_probe" -nt ../src/ops/kernels/hsaco_gates.txt
  test "$D/obj/hsaco_gate.o" -nt "$D/core/generated/hsaco_gates.inc"
  for d in "$D/hs/plain" "$D/hs/plain_heads" "$K/b1" "$D/hs/short" "$D/hs/attn" "$D/hs/q8s_attn"; do
    (cd "$d"; while read -r sha size file; do
      test "$(stat -c%s "$file")" = "$size"
      test "$(sha256sum "$file" | cut -d' ' -f1)" = "$sha"
    done < SHA256SUMS)
  done
  export ROCM_PATH=/opt/rocm-6.4.1
  python3 -I ../src/tools/vj_strict_gate.py --max-vgpr 64 --src ../src/ops/kernels/vj_hy41_q8s_attn.hip "$D/hs/q8s_attn/q8s_attn.hsaco"
fi

exec "$D/bin/q8s_stream_probe" "$1" \
  "$D/hs/plain/vj_kfd_base.hsaco" \
  "$D/hs/plain_heads/ref.hsaco" \
  "$K/b1/nb8.hsaco" \
  "$K/b1/nb12.hsaco" \
  "$K/b1/nb24.hsaco" \
  "$D/hs/short/all.hsaco" \
  "$D/hs/attn/attn.hsaco" \
  "$D/hs/q8s_attn/q8s_attn.hsaco"
