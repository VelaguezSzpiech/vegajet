#!/bin/bash
# build.sh NN: program and all modules of src into work/bNN (needs env.sh limits): host programs, kernels, gate table
set -e
cd "$(dirname "$0")"; . ./env.sh; D=$W/b${1:?number}; mkdir -p $D/obj $D/bin
cmake -S $S -B $D/build -DVEGAJET_CPU_ONLY=ON >$D/cmake.log 2>&1
cmake --build $D/build -j2 --target vj_hsaco_gate vj_isa_scan >>$D/cmake.log 2>&1
cp $D/build/vj_hsaco_gate $D/build/vj_isa_scan $D/bin/
I="-I $D/build/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
{ for f in bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner; do echo $S/core/$f.cpp; done; echo $S/tools/iq_tile_prefill.cpp; echo $S/tools/iq_prefill_decode.cpp; } > $D/list
xargs -P2 -I{} sh -c 'g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c {} -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; tail -5 '$D'/obj/$(basename {}).err; exit 255; }' < $D/list
g++ -o $D/iq_tile_prefill $(ls $D/obj/*.o | grep -v iq_prefill_decode) -fopenmp -lpthread -ldl
g++ -o $D/iq $(ls $D/obj/*.o | grep -v iq_tile_prefill) -fopenmp -lpthread -ldl
[ -n "$NOMOD" ] || python3 -I $W/buildmod.py $D/mod $D/bin/vj_hsaco_gate
git -C $S rev-parse HEAD > $D/commit; git -C $S diff > $D/diff; echo built $D
