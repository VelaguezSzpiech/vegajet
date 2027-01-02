set -eu
export TMPDIR=$PWD
S=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
for k in a b; do
flags=(); if [[ $k = b ]];then flags=(-DVJ_TEST_ROUTER); fi
nice -n19 g++ -std=c++17 -I../src -I../src/tests/iq_dense_host -I../src/include -I$S/src -I$S/include "${flags[@]}" -O2 -Wall -Wextra -Wno-attributes -Wno-unknown-pragmas -no-pie -fsanitize=address,undefined ../src/tests/test_iq_dense_lanes.cpp ggml.o -Wl,--gc-sections -o build26/cpu$k
nice -n19 timeout 50 build26/cpu$k
done
