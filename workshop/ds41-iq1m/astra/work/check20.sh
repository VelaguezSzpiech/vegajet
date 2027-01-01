set -euo pipefail
export TMPDIR=$PWD
for t in clock trace; do
 nice -n19 g++ -std=c++17 -O1 -no-pie -fsanitize=address,undefined -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm ../src/tests/test_ram_t1_$t.cpp link14/{ds41_iq1m_runtime,quant_repacker}.cpp.o -o $t-20
 nice -n19 timeout 35 ./$t-20
done
bash link14.sh 20
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py ../../main/work/kv/hs
for mode in time all; do nice -n19 ./t1-20 --dry /srv/ai/work/*iq1m/*00001-of*.gguf h275.place ../../main/work/kv/hs real20.in card20 $mode; done
