set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
ver=${1:-36}
bash link14.sh idx$ver
VJ_IQ_LIST=1 nice -n19 ./t1-idx$ver --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place hs$ver survey-in unused survey layer
for f in opt san; do
C=-O2; if [ $f = san ]; then C='-O1 -no-pie -fsanitize=address,undefined'; fi
nice -n19 g++ -std=c++17 -I../src -ffp-contract=off $C ../src/tests/test_iq_radix.cpp -o cpu$ver
nice -n19 timeout 50 ./cpu$ver
nice -n19 g++ -std=c++17 $C -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_index_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o idx$ver-$f
nice -n19 timeout 50 ./idx$ver-$f --cpu
done
