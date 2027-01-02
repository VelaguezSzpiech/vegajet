#!/bin/bash
set -eu
cd "$(dirname "$0")"
src=$(realpath ../../src)
rocm=/srv/dev/opt/therock-7.12
export TMPDIR="$PWD" OMP_NUM_THREADS=1
for mode in 10 20; do
    flags=-DM5N_TEN
    if [ "$mode" = 20 ]; then flags="$flags -DM5N_WIDE20"; fi
    "$rocm/lib/llvm/bin/clang++" -DM5N_LONG_SWARM -DM5N_COW $flags -O2 -std=c++20 -Wall -I"$src" -I"$src/ops/kernels/m5n" -I"$rocm/include" paired.cpp "$src/core/gguf_reader.cpp" -o "engine$mode" -L"$rocm/lib" -lcrypto -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib"
done
