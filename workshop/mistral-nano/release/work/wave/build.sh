set -eu
src=$(realpath ../../src)
out=$PWD
rocm=/srv/dev/opt/therock-7.12
g++ -DM5N_LONG_SWARM -std=c++20 -O2 -I"$src" "$src/tests/test_m5n_lanes.cpp" -o tests && ./tests || exit 1
"$rocm/lib/llvm/bin/clang++" -DM5N_LONG_SWARM -O2 -std=c++20 -Wall -I"$src" -I"$src/ops/kernels/m5n" -I"$rocm/include" \
    "$src/tools/m5n/vj_m5n_engine.cpp" "$src/core/gguf_reader.cpp" -o "$out/vj_m5n_engine" \
    -L"$rocm/lib" -lcrypto -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib"
