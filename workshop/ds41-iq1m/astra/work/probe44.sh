set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
for f in opt san; do
C=-O2; if [ $f = san ]; then C='-O1 -no-pie -fsanitize=address,undefined'; fi
nice -n19 g++ -std=c++17 $C -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_prefill_index_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o idx44-$f
nice -n19 timeout 50 ./idx44-$f --cpu
echo PASS CPU $f
done
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py ../../main/work/hs40
