set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
nice -n19 g++ -std=c++17 -I../src -O1 -no-pie -fsanitize=address,undefined ../src/tests/test_iq_index.cpp -o state29
nice -n19 timeout 20 ./state29
bash link14.sh pack29
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py hs29
VJ_IQ_COMPACT=1 nice -n19 ./t1-pack29 --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place hs29 survey-in unused survey layer
for f in opt san; do
C=-O2; if [ $f = san ]; then C='-O1 -no-pie -fsanitize=address,undefined'; fi
nice -n19 g++ -std=c++17 $C -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_index_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o idx29-$f
nice -n19 timeout 50 ./idx29-$f --cpu
done
