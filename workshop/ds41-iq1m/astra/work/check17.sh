set -eu
export TMPDIR=$PWD
C='-O1 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm'
nice -n19 g++ $C -DTEST_MLOCK_FAILURE -Wl,--wrap=mlock ../src/tests/test_ram_eviction.cpp link14/{kfd_runtime,gpu_select,host_preflight,vram_planner,grid_planner,hsaco_bundle,hsaco_gate}.cpp.o -o evict17
nice -n19 timeout 20 ./evict17
for t in startup load session; do nice -n19 g++ $C -fsanitize=address,undefined -no-pie ../src/tests/test_ram_$t.cpp -o check17-$t; nice -n19 timeout 30 ./check17-$t; echo PASS $t; done
nice -n19 g++ $C -fsyntax-only ../src/tools/ram_{dfly_probe,session_probe,registration_probe,iq1m_start}.cpp
