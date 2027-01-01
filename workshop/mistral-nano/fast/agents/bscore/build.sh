#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
B=${B:-/srv/dev-bulk/builds/m5n/fast}
P=${P:-/srv/dev/projects/m5n-fast}
ROCM=${VEGAJET_ROCM_PATH:-/srv/dev/opt/therock-7.12}
TMP="$HERE/tmp"
mkdir -p "$TMP"

bash "$B/verified-build" bscore-flush-co \
  "$ROCM/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 \
  -x hip "$HERE/flush_l2.hip" -o "$TMP/flush_l2.hsaco"

bash "$B/verified-build" bscore-flush-unbundle \
  "$ROCM/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle \
  --input="$TMP/flush_l2.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --output="$TMP/flush_l2.co"

bash "$B/verified-build" bscore-flush-gate \
  python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 40 "$TMP/flush_l2.co"

bash "$B/verified-build" bscore-flush-hdr \
  python3 -c "
import pathlib
data = pathlib.Path('$TMP/flush_l2.co').read_bytes()
hex_bytes = ', '.join(f'0x{b:02x}' for b in data)
hdr = f'#pragma once\\n#include <cstddef>\\nalignas(64) inline constexpr unsigned char kFlushL2Co[] = {{{hex_bytes}}};\\ninline constexpr size_t kFlushL2CoSize = {len(data)};\\n'
pathlib.Path('$HERE/flush_l2_co.hpp').write_text(hdr)
"

bash "$B/verified-build" bscore-probe \
  "$ROCM/lib/llvm/bin/clang++" -O2 -std=c++17 -Wall -Wextra -mfma -D__HIP_PLATFORM_AMD__ \
  -I"$HERE" -I"$ROCM/include" \
  "$HERE/bscore_probe.cpp" \
  -L"$ROCM/lib" -lamdhip64 -Wl,-rpath,"$ROCM/lib" \
  -o "$HERE/bscore_probe"

echo "Built $HERE/bscore_probe"
