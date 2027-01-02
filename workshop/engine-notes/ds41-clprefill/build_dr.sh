#!/bin/bash
# build of iq1m/clprefill-drafts (dr/) into draft1/: draft tool, launch list program, tests, modules (m17u of the draft lane plus csarows, dense p8, long_sel, cut_merge)
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/dr; D=$T/draft1; B=$T/gbuild-dr; mkdir -p $D/obj $D/mod $D/list $D/t; cd $T; export TMPDIR=$T/tmp
cmake -S $S -B $B -DVEGAJET_CPU_ONLY=ON > $D/cmake.log 2>&1; cmake --build $B -j2 --target vj_hsaco_gate >> $D/cmake.log 2>&1; cp $B/vj_hsaco_gate $D/gate
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
I="-I$B/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
{ for f in $F; do echo core/$f; done; echo tools/iq_prefill_decode; } | xargs -P2 -I{} sh -c 'g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c '$S'/{}.cpp -o '$D'/obj/$(basename {}).o 2>'$D'/obj/$(basename {}).err || { echo FAIL {}; grep -m8 error '$D'/obj/$(basename {}).err; exit 255; }'
g++ -o $D/iq $D/obj/*.o -fopenmp -lpthread -ldl; echo tool built
o=$D/list; cd $S; g++ -std=c++17 -O1 -g -fopenmp $I -c core/ds41_iq1m_kfd_backend.cpp -o $o/backend.o & g++ -std=c++17 -O1 -g -fopenmp -fno-access-control $I -c tests/test_iq_long_chain.cpp -o $o/test.o & wait %1; wait %2
rm -f $o/rest.a; ar rcs $o/rest.a $(ls $D/obj/*.o | grep -v "kfd_runtime\|iq_prefill_decode\|kfd_backend"); g++ -fopenmp $o/test.o $o/backend.o $o/rest.a -lpthread -ldl -o $o/order; echo list built
M=$D/mod; rm -f $M/*; cp /srv/dev/projects/ds41-iq1m/clrace3/work/mod/m17u/*.hsaco $M/; rm $M/vj_ds41_iq1m_dense_r64.hsaco; for f in dense_p8 long_sel cut_merge; do cp $T/dm1/mod/vj_ds41_iq1m_$f.hsaco $M/; done
cp $T/tmp/csa_rows_r5.hsaco $M/vj_ds41_iq1m_csa_rows.hsaco
cp /srv/dev/projects/ds41-iq1m/clrace3/work/mod/m18pf/vj_ds41_iq1m_{prepare_pf,post_y_pf}.hsaco $M/ # switch flagpeer, off here; the file check wants them
(cd $M && for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
git -C $S rev-parse HEAD > $D/commit; git -C $S diff HEAD > $D/diff; echo BUILT
