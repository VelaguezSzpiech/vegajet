set -eu
export TMPDIR=$PWD
nice -n19 g++ -std=c++17 -O1 -g0 -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tests/test_ds41_iq1m_runtime.cpp ../src/core/{pretok_families,tool_call_parser,chat_template}.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode*') -o rt22
nice -n19 timeout 35 ./rt22
