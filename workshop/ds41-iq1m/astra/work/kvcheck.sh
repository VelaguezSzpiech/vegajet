set -eu
export TMPDIR=$PWD
bash link14.sh kv21
nice -n19 g++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_kv_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o kvprobe
nice -n19 timeout 35 ./kvprobe --cpu
nice -n19 g++ -std=c++17 -O1 -no-pie -fsanitize=address,undefined -I../src -I../src/include ../src/tests/test_iq_csa32.cpp -o csa21
nice -n19 timeout 35 ./csa21
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py hs21c
nice -n19 ./t1-kv21 --dry /srv/ai/work/*iq1m/*00001-of*.gguf h275.place hs21c real20.in newdir time kv-check
