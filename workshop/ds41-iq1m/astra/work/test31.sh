set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
bash link14.sh planes31
for src in iq_planes_probe iq_csa_probe; do
nice -n19 g++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/$src.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o $src-31
nice -n19 timeout 40 ./$src-31 --cpu
done
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py hs31
VJ_IQ_PAUSE_SEC=45 VJ_IQ_MRI=long nice -n19 ./t1-planes31 --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place hs31 ../../main/work/t26/in26/test-code.in newdir time layer
nice -n19 g++ -std=c++17 -O1 -no-pie -fsanitize=address,undefined -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_planes_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o cpu-plane-san
nice -n19 timeout 45 ./cpu-plane-san --cpu
