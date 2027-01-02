#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
src=/srv/dev-bulk/builds/m5n/release/src
r=/srv/dev/opt/therock-7.12
git -C "$src" show 60b8abcc:tools/m5n/vj_m5n_engine.cpp > host_base.cpp
patch --silent --fuzz=0 -o - host_base.cpp -i host.patch | "$r/lib/llvm/bin/clang++" -x c++ -fsyntax-only -DM5N_LONG_SWARM -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_PACKED -DM5N_LOAD_SSE2 -DM5N_WAVE_SPLIT -DM5N_ROW_INT8 -mssse3 -std=c++20 -I"$src" -I"$src/tools/m5n" -I"$src/ops/kernels/m5n" -I"$r/include" -
echo "PASS INT8 packed host syntax"
