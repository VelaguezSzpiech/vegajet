set -eu
export TMPDIR=$PWD
nice -n19 g++ -O1 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm ../src/tools/ram_iq1m_start.cpp ../src/core/{ds41_iq1m_loader,gguf_reader,kfd_runtime,gpu_select,host_preflight,vram_planner}.cpp -o probe-start
