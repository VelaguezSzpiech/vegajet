set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
bash link14.sh layer22
nice -n19 g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas -pthread -DVJ_CHECK_GGML -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_kv_probe.cpp ggml.o $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o peerprobe
nice -n19 timeout 35 ./peerprobe --cpu
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py hs22p
nice -n19 ./t1-layer22 --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t22/split22/use.place hs22p survey-in newdir survey layer-paired
bash prefix21.sh
bash rt22.sh
