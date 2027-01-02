set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1 VJ_IQ_SHORT_WAVE=1
bash link14.sh wave
nice -n19 ./t1-wave --dry /srv/ai/work/*iq1m/*00001-of*.gguf h275.place ../../main/work/hs40 ../../main/work/t26/in26 newdir survey layer-paired
for c in '-O2' '-O1 -no-pie -fsanitize=address,undefined'; do
nice -n19 g++ -std=c++17 -I../src -ffp-contract=off $c ../src/tests/test_iq_radix.cpp -o cpuwave
nice -n19 timeout 50 ./cpuwave
done
nice -n19 g++ -std=c++17 -O2 -ffp-contract=off -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_index_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o idxwave
nice -n19 timeout 50 ./idxwave --cpu
