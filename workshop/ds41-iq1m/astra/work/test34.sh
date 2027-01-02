set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
for c in '-O2' '-O1 -no-pie -fsanitize=address,undefined'; do
nice -n19 g++ -std=c++17 -I../src -ffp-contract=off $c ../src/tests/test_iq_radix.cpp -o cpu30
nice -n19 timeout 50 ./cpu30
done
nice -n19 g++ -std=c++17 -I../src -O1 -no-pie -fsanitize=address,undefined ../src/tests/test_iq_index.cpp -o state34
nice -n19 timeout 20 ./state34
bash link14.sh index34
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py hs30
VJ_IQ_INDEX_TP=1 VJ_IQ_RADIX=1 VJ_IQ_COMPACT=1 nice -n19 ./t1-index34 --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place hs30 survey-in unused survey layer
for f in opt san; do
C=-O2; if [ $f = san ]; then C='-O1 -no-pie -fsanitize=address,undefined'; fi
nice -n19 g++ -std=c++17 $C -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_index_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o idx34-$f
nice -n19 timeout 50 ./idx34-$f --cpu
done
