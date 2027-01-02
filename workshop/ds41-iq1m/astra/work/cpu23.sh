set -eu
export TMPDIR=$PWD
S=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml
for t in "$@";do
nice -n19 g++ -std=c++17 -I../src -I../src/include -I$S/src -I$S/include -DVJ_IQ_TYPE=$t ${EXTRA:-} -O2 -Wall -Wextra -Wno-unknown-pragmas -no-pie -fsanitize=address,undefined ../src/tests/test_iq_wave_x.cpp ggml.o -Wl,--gc-sections -o wave23/cpu$t
nice -n19 timeout 25 wave23/cpu$t
done
