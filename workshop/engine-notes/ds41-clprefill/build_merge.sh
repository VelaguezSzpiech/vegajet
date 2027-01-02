#!/bin/bash
# build of overnight/staging-prompt (merge/) into m1/, and the launch list program for merge/ and for its base ec6cc013 (base/)
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/merge; D=$T/m1; B=$T/gbuild-m; cd $T; export TMPDIR=$T/tmp
git -C $S diff --quiet HEAD; git -C $S rev-parse HEAD > $D/commit
cmake -S $S -B $B -DVEGAJET_CPU_ONLY=ON > $D/cmake.log 2>&1; cmake --build $B -j2 --target vj_hsaco_gate vj_isa_scan >> $D/cmake.log 2>&1; cp $B/vj_hsaco_gate $D/bin/
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
I="-I$B/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
{ for f in $F; do echo core/$f; done; echo tools/iq_tile_prefill; echo tools/iq_prefill_decode; } | xargs -P2 -I{} sh -c 'g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c '$S'/{}.cpp -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; grep -m5 error '$D'/obj/$(basename {}).err; exit 255; }'
g++ -o $D/iq_tile_prefill $(ls $D/obj/*.o | grep -v iq_prefill_decode) -fopenmp -lpthread -ldl; g++ -o $D/iq $(ls $D/obj/*.o | grep -v iq_tile_prefill) -fopenmp -lpthread -ldl; echo tools built
list(){ # source, generated folder, output, objects
  local s=$1 g=$2 o=$3 i="-I$2 -I$1 -I$1/include -I$1/tools -I/usr/include/libdrm"; cd $s
  g++ -std=c++17 -O1 -g -fopenmp $i -c core/ds41_iq1m_kfd_backend.cpp -o $o/backend.o & g++ -std=c++17 -O1 -g -fopenmp -fno-access-control $i -c tests/test_iq_long_chain.cpp -o $o/test.o & wait %1; wait %2; rm -f $o/rest.a; ar rcs $o/rest.a $(ls $4/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|iq_tile_prefill\|kfd_backend"); g++ -fopenmp $o/test.o $o/backend.o $o/rest.a -lpthread -ldl -o $o/order; }
mkdir -p $D/list $D/base/obj $D/base/list; (list $S $B/generated $D/list $D/obj); echo list merge built
cmake -S $T/base -B $T/gbuild-b -DVEGAJET_CPU_ONLY=ON > $D/base/cmake.log 2>&1; cmake --build $T/gbuild-b -j2 --target vj_hsaco_gate >> $D/base/cmake.log 2>&1
Ib="-I$T/gbuild-b/generated -I$T/base -I$T/base/include -I$T/base/tools -I/usr/include/libdrm"
for f in $F; do echo core/$f; done | xargs -P2 -I{} sh -c 'g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$Ib"' -c '$T'/base/{}.cpp -o '$D'/base/obj/$(basename {}).o 2>/dev/null || { echo FAIL base {}; exit 255; }'
(list $T/base $T/gbuild-b/generated $D/base/list $D/base/obj); echo list base built
python3 -I $T/buildmod.py $D/mod $D/bin/vj_hsaco_gate $S; echo BUILT
