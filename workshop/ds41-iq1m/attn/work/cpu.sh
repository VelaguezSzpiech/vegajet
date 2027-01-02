set -eu
export TMPDIR=$PWD
S=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
g++ -std=c++17 -I../src -I../src/tests/iq_dense_host -I../src/include -I$S/src -I$S/include -O2 -Wall -Wextra -Wno-attributes -Wno-unknown-pragmas -no-pie -fsanitize=address,undefined ../src/tests/test_iq_dense_lanes.cpp ../../astra/work/ggml.o -Wl,--gc-sections -o build/cpu
timeout 55 build/cpu base & base=$!
timeout 55 build/cpu ob & ob=$!
timeout 55 build/cpu qa64 & qa64=$!
timeout 55 build/cpu wide
wait $qa64
wait $ob
wait $base
