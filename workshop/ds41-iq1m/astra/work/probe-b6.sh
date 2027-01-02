set -eu
export TMPDIR=$PWD
nice -n19 g++ -O1 -std=c++17 -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/ram_dfly_probe.cpp ../src/core/{kfd_runtime,gpu_select,host_preflight,vram_planner,grid_planner,hsaco_gate,hsaco_isa_scan,hsaco_bundle}.cpp -o probe-b6
