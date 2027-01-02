#!/bin/bash
# builds engine tool + kernel folder from main/src into main/work/step/$1 (about 40 s)
set -e; W=/srv/dev/projects/ds41-iq1m/main/work; S=${SRC:-$W/../src}; D=$W/step/$1; GB=$W/rf/gbuild${SRC:+_$1}; mkdir -p $D/obj; export TMPDIR=$W/gtmp
nice cmake -S $S -B $GB -DVEGAJET_CPU_ONLY=ON >$D/gate.log 2>&1; nice cmake --build $GB -j2 --target vj_hsaco_gate >>$D/gate.log 2>&1; mkdir -p $W/rf/gatebin${SRC:+_$1}; cp $GB/vj_hsaco_gate $W/rf/gatebin${SRC:+_$1}/
I="-I $GB/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
for f in bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner; do echo $S/core/$f.cpp; done > $D/list; echo $S/tools/iq_prefill_decode.cpp >> $D/list
xargs -P 2 -I{} sh -c 'nice g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c {} -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; tail -5 '$D'/obj/$(basename {}).err; exit 1; }' < $D/list
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl
cd $W/rf; GATEBIN=$W/rf/gatebin${SRC:+_$1} SRC=$S python3 -I /srv/dev/projects/ds41-iq1m/clint/work/buildmod2.py ../step/$1/mod > $D/mod.log || { tail -4 $D/mod.log; exit 1; }; tail -2 $D/mod.log
git -C $S rev-parse HEAD > $D/commit; echo built $1
