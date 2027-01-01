#!/bin/bash
# build of iq1m/merge-dec2 (its second commit) into dec3b/: every object is compiled from the candidate, nothing copied but the 235 modules (their sources are the same as in 5cf92e30, checked)
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$T/dec3; D=$T/dec3b; B=$T/gbuild-ship; mkdir -p $D/obj $D/mod $D/list $D/t; export TMPDIR=$T/tmp
git -C $S diff --cached --quiet 5cf92e30 -- ops planner models cmake CMakeLists.txt core/ops || { echo "kernel sources differ from chat5"; exit 1; }
cp $T/chat5/mod/* $D/mod/; cp $T/chat5/gate $D/gate
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
I="-I$B/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
{ for f in $F; do echo core/$f; done; echo tools/iq_prefill_decode; echo tools/iq_tile_prefill; } | xargs -P6 -I{} sh -c 'g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c '$S'/{}.cpp -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; grep -m8 error '$D'/obj/$(basename {}).err; exit 255; }'
g++ -o $D/iq $(ls $D/obj/*.o | grep -v iq_tile_prefill) -fopenmp -lpthread -ldl; g++ -o $D/iq_tile_prefill $(ls $D/obj/*.o | grep -v iq_prefill_decode) -fopenmp -lpthread -ldl; echo tool built
o=$D/list; cd $S; g++ -std=c++17 -O1 -g -fopenmp $I -c core/ds41_iq1m_kfd_backend.cpp -o $o/backend.o & g++ -std=c++17 -O1 -g -fopenmp -fno-access-control $I -c tests/test_iq_long_chain.cpp -o $o/test.o & wait %1; wait %2
rm -f $o/rest.a; ar rcs $o/rest.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|iq_tile_prefill\|kfd_backend"); g++ -fopenmp $o/test.o $o/backend.o $o/rest.a -lpthread -ldl -o $o/order; echo list built
git -C $S rev-parse HEAD > $D/commit; git -C $S diff HEAD > $D/diff; echo BUILT
