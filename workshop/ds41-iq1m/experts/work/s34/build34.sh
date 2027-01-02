#!/bin/bash
set -e
P=/srv/dev/projects/ds41-iq1m
S=$P/experts/src
W=$P/experts/work/s34
GB=$P/experts/work/build_gates34
export TMPDIR=$W/gtmp
nice -n19 cmake -S $S -B $GB -DVEGAJET_CPU_ONLY=ON >$W/gate.log 2>&1
nice -n19 cmake --build $GB -j2 --target vj_hsaco_gate >>$W/gate.log 2>&1
I="-I $GB/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
for f in bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner; do echo $S/core/$f.cpp; done > $W/list
echo $S/tools/iq_prefill_decode.cpp >> $W/list
xargs -P 2 -I{} sh -c 'nice -n19 g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c {} -o '$W'/obj/$(basename {}).o 2>'$W'/obj/$(basename {}).err || { echo FAIL {}; tail -5 '$W'/obj/$(basename {}).err; exit 1; }' < $W/list
g++ -o $W/iq $W/obj/*.o -fopenmp -lpthread -ldl
cd $W && SRC=$S python3 -I buildmod34.py > $W/mod.log 2>&1 || { tail -6 $W/mod.log; exit 1; }
tail -4 $W/mod.log
git -C $S rev-parse HEAD > $W/commit
echo built34
