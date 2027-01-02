#!/bin/bash
# buildall.sh   kernels of the products, gate table, probe, address test, simulator list, in the order that avoids an old table
set -e; cd /srv/dev/projects/hy41-flash/draft/src; b=/srv/dev-bulk/builds/hy41/draft/tp; export TMPDIR=$b; I="-I. -I$b/cmake/generated -Iinclude -I/usr/include/libdrm"
SH=${SH:-../../light.sh} ../work/buildblock.sh kernels ${K:-l}; ../work/buildblock.sh gates; ../work/buildblock.sh objects hsaco_gate; ../work/buildblock.sh probe
../../light.sh g++ -std=c++20 -O1 -Wall $I tests/test_hy41_draft_addr.cpp -o $b/test_addr
../../light.sh g++ -std=c++20 -O1 -Wall $I tools/hy41_draft_simstep.cpp $b/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $b/simstep
cp $b/realstep $b/realstep.old; ../../light.sh g++ -std=c++20 -O2 -march=native -ffp-contract=off -w -DHY41_EMU $I tests/test_hy41_draft_realstep.cpp $b/obj/gguf_reader.o -o $b/realstep.new
../../light.sh timeout 100 $b/test_addr > ../work/addrcheck22.log 2>&1 || true; tail -n 6 ../work/addrcheck22.log; echo ALLBUILT
