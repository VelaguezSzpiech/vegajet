set -eu
export TMPDIR=$PWD
S=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
nice -n19 gcc -O2 -ffunction-sections -fdata-sections -I$S/src -I$S/include -c $S/src/ggml-quants.c -o ggml.o
nice -n19 g++ -std=c++17 -I../src -I../src/tests/iq_dense_host -I../src/include -I$S/src -I$S/include -DVJ_TEST_ROUTER -O2 -Wall -Wextra -Wno-attributes -Wno-unknown-pragmas -no-pie -fsanitize=address,undefined ../src/tests/test_iq_dense_lanes.cpp ggml.o -Wl,--gc-sections -o bfcpu
nice -n19 timeout 50 ./bfcpu
VJ_IQ_MRI=long nice -n19 timeout 40 ./t1-direct --dry /srv/ai/work/*iq1m/*00001-of*.gguf h275.place joinedbf ../../main/work/t26/in26/test-code.in newdir time layer
