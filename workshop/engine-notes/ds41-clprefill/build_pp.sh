#!/bin/bash
# build of iq1m/clprefill-p8-prompt (pp/) into p2/: tools, launch list program, modules (dm1 plus the prompt kernels for p8 from pq/b and pq/f)
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/pp; D=$T/p2; B=$T/gbuild-pp; cd $T; export TMPDIR=$T/tmp
git -C $S rev-parse HEAD > $D/commit; git -C $S diff HEAD > $D/diff
cmake -S $S -B $B -DVEGAJET_CPU_ONLY=ON > $D/cmake.log 2>&1; cmake --build $B -j2 --target vj_hsaco_gate vj_isa_scan >> $D/cmake.log 2>&1; cp $B/vj_hsaco_gate $D/bin/; cp $B/vj_hsaco_gate $D/gate
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
I="-I$B/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
{ for f in $F; do echo core/$f; done; echo tools/iq_tile_prefill; echo tools/iq_prefill_decode; } | xargs -P2 -I{} sh -c 'g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c '$S'/{}.cpp -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; grep -m5 error '$D'/obj/$(basename {}).err; exit 255; }'
g++ -o $D/iq_tile_prefill $(ls $D/obj/*.o | grep -v iq_prefill_decode) -fopenmp -lpthread -ldl; g++ -o $D/iq $(ls $D/obj/*.o | grep -v iq_tile_prefill) -fopenmp -lpthread -ldl; echo tools built
o=$D/list; cd $S; g++ -std=c++17 -O1 -g -fopenmp $I -c core/ds41_iq1m_kfd_backend.cpp -o $o/backend.o & g++ -std=c++17 -O1 -g -fopenmp -fno-access-control $I -c tests/test_iq_long_chain.cpp -o $o/test.o & wait %1; wait %2
rm -f $o/rest.a; ar rcs $o/rest.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|iq_tile_prefill\|kfd_backend"); g++ -fopenmp $o/test.o $o/backend.o $o/rest.a -lpthread -ldl -o $o/order; echo list built
cp $T/dm1/mod/*.hsaco $D/mod/; cp $T/pq/d/*_p8.hsaco $T/pq/f/*_p8.hsaco $D/mod/
(cd $D/mod && for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS); echo BUILT
