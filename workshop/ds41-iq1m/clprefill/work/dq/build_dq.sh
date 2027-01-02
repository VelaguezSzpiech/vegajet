#!/bin/bash
# build_dq.sh NAME: gate, the p8 module and the card tool of the dense branch, everything on /srv/dev-bulk
set -e; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; S=$T/dense; D=$T/$1; B=$T/gbuild; mkdir -p $D/mod $D/obj $T/tmp; export TMPDIR=$T/tmp
P=/srv/dev/projects/ds41-iq1m; O=/opt/rocm-6.4.1/lib/llvm/bin
cmake -S $S -B $B -DVEGAJET_CPU_ONLY=ON > $D/cmake.log 2>&1; cmake --build $B -j2 --target vj_hsaco_gate vj_isa_scan >> $D/cmake.log 2>&1
cp $B/vj_hsaco_gate $D/
for m in vj_kfd_base vj_ds41_iq1m_dense_m6_f32 vj_ds41_iq1m_dense_row1; do cp $P/cldense/work/mod/p2/$m.hsaco $D/mod/; done
/opt/rocm-6.4.1/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include -mllvm -pragma-unroll-threshold=1000000 -o $D/obj/p8.b $S/ops/kernels/vj_ds41_iq1m_dense_p8.hip
$O/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/obj/p8.b --output=$D/mod/vj_ds41_iq1m_dense_p8.hsaco --unbundle
$D/vj_hsaco_gate $D/mod/vj_ds41_iq1m_dense_p8.hsaco && echo "gate ok"
$O/llvm-objdump -d $D/mod/vj_ds41_iq1m_dense_p8.hsaco > $D/obj/p8.s; python3 $S/tools/scalar_in_flight.py $D/obj/p8.s p8_
I="-I$B/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
for f in bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest; do echo core/$f; done > $D/list; echo tools/iq_dense_p8_card >> $D/list
xargs -a $D/list -P2 -I{} sh -c 'g++ -std=c++17 -O3 -DNDEBUG -fopenmp '"$I"' -c '$S'/{}.cpp -o '$D'/obj/$(basename {}).o'
g++ -o $D/p8card $D/obj/*.o -fopenmp -lpthread -ldl
(cd $D/mod && for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS); git -C $S rev-parse HEAD > $D/commit; git -C $S diff HEAD > $D/diff; echo "built $D"
