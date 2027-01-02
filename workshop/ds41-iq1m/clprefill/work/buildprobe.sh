#!/bin/bash
set -e; cd /srv/dev/projects/ds41-iq1m/clprefill/work; mkdir -p obj; export TMPDIR=$PWD/tmp
G=${GEN:-../../astra/work/pre75/build/generated}; [ -d $G ] || G=../../main/work/t43/gen/generated
C="-O2 -std=c++17 -fopenmp -pthread -I../src -I../src/include -I../src/tools -I$G -I/usr/include/libdrm"
t=${1:-iq_tile_probe}
printf '%s\n' ../src/tools/$t.cpp ../src/core/{ds41_iq1m_runtime,ds41_iq1m_loader,ds41_iq1m_plan,ds41_iq1m_kfd_backend,gguf_reader,kfd_runtime,gpu_select,host_preflight,vram_planner,grid_planner,hsaco_bundle,hsaco_gate,quant_repacker,bpe_tokenizer,pretok_families,tokenizer}.cpp | while read f; do o=obj/$(basename $f).o; if [ ! -e $o ] || [ -n "$(find ../src/core ../src/tools ../src/ops ../src/include -newer $o \( -name '*.hpp' -o -path "*$(basename $f)" \) | head -1)" ]; then echo $f; fi; done | xargs -r -P2 -I{} sh -c 'nice -n15 g++ '"$C"' -c {} -o obj/$(basename {}).o || exit 255'
nice g++ -fopenmp -pthread -o $t obj/$t.cpp.o $(ls obj/*.o | grep -v 'obj/iq_\|obj/ds41_iq1m_tile') -ldl; echo built $t
