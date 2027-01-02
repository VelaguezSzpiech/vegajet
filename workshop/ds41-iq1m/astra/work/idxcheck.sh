set -eu
export TMPDIR=$PWD
nice -n19 g++ -std=c++17 -I../src -O1 -no-pie -fsanitize=address,undefined ../src/tests/test_iq_index.cpp -o idxstate
nice -n19 timeout 20 ./idxstate
touch link14/.stamp
REBUILD=yes bash link14.sh idx21
nice -n19 g++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_index_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o idxprobe
nice -n19 timeout 35 ./idxprobe --cpu
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py hs21c
nice -n19 ./t1-idx21 --dry /srv/ai/work/*iq1m/*00001-of*.gguf h275.place hs21c real20.in newdir time index-check
