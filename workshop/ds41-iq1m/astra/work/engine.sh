set -eu
export TMPDIR=$PWD
C='-std=c++17 -I../src -I../src/include -I/usr/include/libdrm -pthread -O1 -g -Wall -Wextra -ffunction-sections -fdata-sections -Wl,--gc-sections'
nice -n19 g++ $C ../src/tools/ram_iq1m_dry.cpp ../src/core/{ds41_iq1m_loader,gguf_reader,safetensors_reader}.cpp -o dry
nice -n19 g++ $C -fsanitize=address,undefined -no-pie ../src/tests/test_ram_engine.cpp ../src/core/{ds41_iq1m_loader,gguf_reader}.cpp -o engine
nice -n19 timeout 35 ./engine
