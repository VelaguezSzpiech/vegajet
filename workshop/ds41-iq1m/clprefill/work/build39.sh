#!/bin/bash
set -e
N=${1:?name}; R=/srv/dev/projects/ds41-iq1m/clprefill; S=$R/work/stg; W=$R/work; D=$W/pre$N
mkdir -p $D/obj $D/bin
export TMPDIR=$W/tmp; mkdir -p $TMPDIR
B=$W/pre37/build; ln -sfn ../pre37/build $D/build # the existing tree, no new one
nice -n19 cmake -S $S -B $B -DVEGAJET_CPU_ONLY=ON >$D/cmake.log 2>&1
nice -n19 cmake --build $B -j2 --target vj_hsaco_gate vj_isa_scan >>$D/cmake.log 2>&1
cp $B/vj_hsaco_gate $D/bin/vj_hsaco_gate; cp $B/vj_isa_scan $D/bin/vj_isa_scan
python3 -I $W/buildmod_stg.py $D/mod $D/bin/vj_hsaco_gate
I="-I $D/build/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
{ for f in bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest; do echo $S/core/$f.cpp; done; echo $S/tools/iq_tile_prefill.cpp; echo $S/tools/iq_prefill_decode.cpp; } > $D/list
cat $D/list | xargs -P2 -I{} sh -c 'nice -n19 g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c {} -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; tail -5 '$D'/obj/$(basename {}).err; exit 1; }'
nice -n19 g++ -o $D/iq_tile_prefill $(ls $D/obj/*.o | grep -v iq_prefill_decode) -fopenmp -lpthread -ldl
nice -n19 g++ -o $D/iq $(ls $D/obj/*.o | grep -v iq_tile_prefill) -fopenmp -lpthread -ldl
git -C $S rev-parse HEAD > $D/commit; git -C $S diff > $D/diff
echo built $D
