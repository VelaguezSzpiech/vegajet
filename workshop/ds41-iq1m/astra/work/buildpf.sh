#!/bin/bash
set -e
N=${1:?name}; R=/srv/dev/projects/ds41-iq1m/astra; S=$R/src; W=$R/work; D=$W/pre$N
mkdir -p $D/obj $W/bin
export TMPDIR=$W/gtmp_pf; mkdir -p $TMPDIR
nice -n19 cmake -S $S -B $D/build -DVEGAJET_CPU_ONLY=ON >$D/cmake.log 2>&1
nice -n19 cmake --build $D/build -j2 --target vj_hsaco_gate vj_isa_scan >>$D/cmake.log 2>&1
cp $D/build/vj_hsaco_gate $W/bin/vj_hsaco_gate; cp $D/build/vj_isa_scan $W/bin/vj_isa_scan
python3 -I $W/buildmod_pf.py $D/mod $W/bin/vj_hsaco_gate
I="-I $D/build/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
{ for f in bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner; do echo $S/core/$f.cpp; done; echo $S/tools/iq_prefill_decode.cpp; } > $D/list
cat $D/list | xargs -P2 -I{} sh -c 'nice -n19 g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c {} -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; tail -5 '$D'/obj/$(basename {}).err; exit 1; }'
nice -n19 g++ -o $D/iq_prefill_decode $D/obj/*.o -fopenmp -lpthread -ldl
echo built $D/iq_prefill_decode $D/mod
