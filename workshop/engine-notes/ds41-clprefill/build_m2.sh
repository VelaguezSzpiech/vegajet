#!/bin/bash
# build of overnight/staging-prompt (merge/) into m1/, and the launch list program for merge/ and for its base ec6cc013 (base/)
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/merge; D=$T/m2; B=$T/gbuild-m; mkdir -p $D/bin $D/obj $D/list; cd $T; export TMPDIR=$T/tmp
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
mkdir -p $D/mods $D/t $D/order; cp $T/m1/mods/*.hsaco $T/m1/mods/SHA256SUMS $D/mods/; cp $D/bin/vj_hsaco_gate $D/gate; cp $T/m1/order48.py $T/m1/lost48.py $T/m1/race48.py $D/; sed -i "s,/m1/order/,/m2/order/,g" $D/order48.py $D/lost48.py $D/race48.py
git -C $S diff 33313853 HEAD --stat -- ops | tail -1 | grep . && { echo "KERNELS CHANGED: modules of m1 are not valid"; exit 1; }; echo BUILT
