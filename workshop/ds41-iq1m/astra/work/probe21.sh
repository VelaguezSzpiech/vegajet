set -eu
export TMPDIR=$PWD
nice -n19 g++ -std=c++17 -O2 -Wall -Wextra -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_csa_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o probe21
nice -n19 timeout 35 ./probe21 --cpu
bash phases.sh
