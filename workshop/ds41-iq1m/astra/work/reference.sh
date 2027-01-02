set -eu
export TMPDIR=$PWD
nice -n19 g++ -O1 -std=c++17 -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -fsanitize=address,undefined -no-pie ../src/tests/test_ram_dfly_reference.cpp ../src/core/{ds41_iq1m_loader,quant_repacker,quant_unpackers}.cpp -o reference
nice -n19 timeout 35 ./reference
echo PASS
