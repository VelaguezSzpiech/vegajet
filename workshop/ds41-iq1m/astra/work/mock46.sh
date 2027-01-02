set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
P=${1:-../src}; obj=${2:-whole46}; C='-O1 -no-pie -fsanitize=address,undefined'
nice -n19 g++ $C -std=c++17 -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I$P -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tests/test_iq_prefill_engine.cpp $(find $obj -name '*.o' ! -name 'iq_prefill_decode*') -o $obj/mock46
nice -n19 timeout 50 ./$obj/mock46 /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place
