set -eu
export TMPDIR=$PWD VJ_IQ_QUERY=1
P=${1:-../src}; obj=${2:-whole47}
nice -n19 g++ -O2 -std=c++17 -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I$P -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tests/test_iq_prefill_engine.cpp $(find $obj -name '*.o' ! -name 'iq_prefill_decode*') -o $obj/mocklong
for variant in 1 hc 0; do
 VJ_IQ_SITES=$variant /usr/bin/time -v nice -n19 timeout 50 ./$obj/mocklong /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place --long
done
