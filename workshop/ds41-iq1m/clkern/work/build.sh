#!/bin/bash
# build.sh NAME: engine tool + kernels from clkern/src into clkern/work/step/NAME
set -e; P=/srv/dev/projects/ds41-iq1m; W=$P/clkern/work; S=$P/clkern/src; D=$W/step/$1; GB=$W/gbuild; mkdir -p $D/obj $W/gatebin $W/tmp; export TMPDIR=$W/tmp
nice cmake -S $S -B $GB -DVEGAJET_CPU_ONLY=ON >$D/gate.log 2>&1; nice cmake --build $GB -j2 --target vj_hsaco_gate >>$D/gate.log 2>&1; cp $GB/vj_hsaco_gate $W/gatebin/
I="-I $GB/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
for f in bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner; do echo $S/core/$f.cpp; done > $D/list; echo $S/tools/iq_prefill_decode.cpp >> $D/list
xargs -P 2 -I{} sh -c 'nice g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c {} -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; tail -5 '$D'/obj/$(basename {}).err; exit 1; }' < $D/list
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
cd $W/tmp; GATEBIN=$W/gatebin SRC=$S python3 -I $P/main/work/rf/buildmod.py ../../../clkern/work/step/$1/mod > $D/mod.log || { tail -4 $D/mod.log; exit 1; }; tail -2 $D/mod.log
git -C $S rev-parse HEAD > $D/commit; echo built $1
