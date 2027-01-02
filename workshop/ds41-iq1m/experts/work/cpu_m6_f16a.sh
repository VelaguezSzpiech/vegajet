#!/usr/bin/env bash
set -eu
export TMPDIR=$PWD
S=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
mkdir -p build
nice -n19 g++ -std=c++17 -I../src -I../src/include -I../src/tests/iq_dense_host -I$S/src -I$S/include \
  -DVJ_IQ_TYPE=19 -DVJ_IQ_OP=2 -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-attributes \
  -no-pie -fsanitize=address,undefined ../src/tests/test_iq_m6_f16a.cpp ggml.o -Wl,--gc-sections \
  -o build/cpu_m6_f16a_cvt
nice -n19 timeout 35 build/cpu_m6_f16a_cvt
for op in 0 1 3; do
  for t in 19 29 16 17 22; do
    nice -n19 g++ -std=c++17 -I../src -I../src/include -I../src/tests/iq_dense_host -I$S/src -I$S/include \
      -DVJ_IQ_TYPE=$t -DVJ_IQ_OP=$op -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-attributes \
      -no-pie -fsanitize=address,undefined ../src/tests/test_iq_m6_f16a.cpp ggml.o -Wl,--gc-sections \
      -o build/cpu_m6_f16a_${op}_${t}
    nice -n19 timeout 35 build/cpu_m6_f16a_${op}_${t}
  done
done
