#!/bin/bash
# Build the lane measurement tool; the matching baseline module bundle is separate.
set -e; W=/srv/dev/projects/ds41-iq1m/clmri/work; R=/srv/dev/projects/ds41-iq1m; S=$R/clmri/src; D=$W/step/$1; GB=$W/gbuild; mkdir -p $D/obj $W/tmp; export TMPDIR=$W/tmp
if [[ ! -s $GB/generated/hsaco_gates.inc || $S/ops/kernels/hsaco_gates.txt -nt $GB/generated/hsaco_gates.inc ]]; then
    nice -n 15 cmake -S "$S" -B "$GB" -DVEGAJET_CPU_ONLY=ON >"$W/gate.log" 2>&1
    nice -n 15 cmake --build "$GB" -j2 --target vj_hsaco_gate >>"$W/gate.log" 2>&1
fi
I="-I $GB/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
for f in bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner; do echo $S/core/$f.cpp; done > $D/list; echo $S/tools/iq_prefill_decode.cpp >> $D/list
xargs -P 2 -I{} sh -c 'nice g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c {} -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; tail -5 '$D'/obj/$(basename {}).err; exit 1; }' < $D/list
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
git -C $S rev-parse HEAD > $D/commit; echo built $1
