#!/bin/bash
# x64.sh cpu|hip|probe   Expert down in tiles of 64 rows: emulator test on real weights, modules, probe. Through ../../light.sh or sim.sh.
set -e -o pipefail; cd /srv/dev/projects/hy41-flash/split/src; O=${O:-/srv/dev-bulk/builds/hy41/split8/x64}; mkdir -p $O/mod $O/tmp; export TMPDIR=$O/tmp
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S
case $1 in
cpu) for f in ${2:-18 21 23}; do L=$([ $f = 18 ] && echo "1 5 7" || { [ $f = 21 ] && echo "8 13 18" || echo "19 30 41"; })
     g++ -std=c++20 -O2 -march=haswell -ffp-contract=off -w -DHY41_EMU -DVJ_HY_FMT=$f $X -I. tests/test_hy41_down_x64.cpp core/gguf_reader.cpp -o $O/test$f; timeout 900 $O/test$f $M-00001-of-00002.gguf $M-00002-of-00002.gguf $L; done;;
cpugu) for f in ${2:-16 22 18 21 23}; do case $f in 16) L="1 5";; 22) L="6 14";; 18) L="16 18";; 21) L="19 29";; *) L="30 41";; esac
     g++ -std=c++20 -O2 -march=haswell -ffp-contract=off -w -DHY41_EMU -DVJ_HY_FMT=$f -DVJ_X64_GU=1 $X -I. tests/test_hy41_gu_x64.cpp core/gguf_reader.cpp -o $O/testgu$f; timeout 900 $O/testgu$f $M-00001-of-00002.gguf $M-00002-of-00002.gguf $L; done;;
hipgu) HY=gu bash $0 hip "${2:-16 22 18 21 23}";;
hip) T=${TC:-/opt/rocm-6.4.1}
     one() { n=$1; s=$2; shift 2; ROCM_PATH=$T $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I. "$@" -DVJ_HY_NAME=$n -x hip ops/kernels/$s.hip -o $O/$n.bundle
       $T/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/mod/$n.hsaco; rm $O/$n.bundle; $T/llvm/bin/llvm-objdump -d $O/mod/$n.hsaco > $O/$n.isa
       echo "$n $(/opt/rocm-6.4.1/llvm/bin/llvm-readelf --notes $O/mod/$n.hsaco | grep -E 'vgpr_count|sgpr_count|vgpr_spill|sgpr_spill|group_segment_fixed|private_segment_fixed' | tr -s ' ' | tr '\n' ' ')"; }
     for f in ${2:-18 21 23}; do one vj_hy41_${HY:-down}_x64${SFX}_$f vj_hy41_down_x64 -ffp-contract=off -DVJ_X64_GU=$([ "$HY" = gu ] && echo 1 || echo 0) -DVJ_HY_FMT=$f -DVJ_HY_VGPR=${VGPR:-48} $X; done;;
probe) grep -q gu_x64 $O/cmake/generated/hsaco_gates.inc 2>/dev/null || cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1; F="-std=c++20 -O2 -w -I. -Iinclude -I$O/cmake/generated -I/usr/include/libdrm"; mkdir -p $O/obj
     for f in kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner gguf_reader; do [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || g++ $F -c core/$f.cpp -o $O/obj/$f.o; done
     g++ $F tools/hy41_down_x64_probe.cpp $O/obj/*.o -lpthread -ldl -o $O/probe; g++ $F tools/hy41_gu_x64_probe.cpp $O/obj/*.o -lpthread -ldl -o $O/probegu; echo probe $(grep -c VJ_VA_SLIDE $O/probe);;
esac
