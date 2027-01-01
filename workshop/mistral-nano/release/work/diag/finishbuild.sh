set -eu
src=$(realpath ../../src)
out=$PWD
rocm=/srv/dev/opt/therock-7.12
"$rocm/lib/llvm/bin/clang++" -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_LOAD_SSE2 -DM5N_TEN -DM5N_WIDE30 -DM5N_ONCE -DM5N_SUFFIX -DM5N_RADIX -DM5N_TAGS -O2 -std=c++20 -Wall -I"$src" -I"$src/ops/kernels/m5n" -I"$rocm/include" \
    "$src/tools/m5n/vj_m5n_engine.cpp" "$src/core/gguf_reader.cpp" "$src"/core/suffix_{trie,pool,governor}.cpp -o "$out/vj_m5n_engine" \
    -L"$rocm/lib" -lcrypto -lhsa-runtime64 -pthread -Wl,-rpath,"$rocm/lib"
