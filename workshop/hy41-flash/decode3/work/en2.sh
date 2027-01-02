#!/bin/bash
# en2.sh kernel | cpu     (through ../../light.sh or heavy.sh). Files are overwritten, nothing is deleted.
set -e
cd /srv/dev/projects/hy41-flash/decode3/src; O=/srv/dev-bulk/builds/hy41/decode3; mkdir -p $O/mod $O/obj; export TMPDIR=$O
n=vj_hy41_engram2
case $1 in
kernel) T=${T:-/opt/rocm-6.4.1}
  ROCM_PATH=$T $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -fuse-cuid=none -std=c++17 -I. -x hip ops/kernels/$n.hip -o $O/$n.bundle
  $T/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/mod/$n.hsaco
  $T/llvm/bin/llvm-objdump -d $O/mod/$n.hsaco > $O/$n.isa
  /opt/rocm-6.4.1/llvm/bin/llvm-readelf --notes $O/mod/$n.hsaco | grep -E '\.name: +vj|vgpr_count|sgpr_count|spill|group_segment_fixed|private_segment_fixed' | tr -s ' ' | paste -sd' ' ;;
cpu) F="-std=c++20 -O2 -w -march=haswell -ffp-contract=off -DHY41_EMU -I. -x c++"
  for k in $n vj_hy41_step vj_hy41_q8s_attn; do g++ $F -c ops/kernels/$k.hip -o $O/obj/$k.emu.o; done
  g++ $F -include tests/hy41_emu_amd.hpp -c ops/kernels/vj_hy41_engram.hip -o $O/obj/vj_hy41_engram.emu.o; g++ $F -c ops/kernels/vj_hy41_site.hip -o $O/obj/vj_hy41_site.emu.o
  g++ -std=c++20 -O2 -w -I. -c core/gguf_reader.cpp -o $O/obj/gguf_reader.o
  g++ $F -c tests/test_hy41_engram2.cpp -o $O/obj/test_engram2.o
  g++ $O/obj/test_engram2.o $O/obj/*.emu.o $O/obj/gguf_reader.o -o $O/test_engram2 ;;
gates) cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1; grep -c site_engram $O/cmake/generated/hsaco_gates.inc ;;
core) for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do g++ -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c core/$f.cpp -o $O/obj/$f.o; done; echo built core ;;
engine) g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o
  g++ $O/obj/{hy41_engine,gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/hy41_engine; echo built engine ;;
modgate) M=$O/bundle/mod; mkdir -p $M; cp -n /srv/dev-bulk/builds/hy41/attn/lin/bundle/mod/*.hsaco $M/; cp $O/mod/$n.hsaco $M/
  (cd $M; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
  g++ -std=c++20 -O1 -w -I. -Iinclude -I$O/cmake/generated tests/test_hy41_module_gate.cpp $O/obj/{hsaco_gate,hsaco_bundle,grid_planner}.o -o $O/test_gate; $O/test_gate $M/$n.hsaco ;;
code) C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2; M=$O/bundle/mod
  $O/arm_list $C@card@lines > $O/l-base; $O/arm_list $C+engram2@card@lines > $O/l-en2
  python3 -B tools/hy41_icache.py $M $O/l-en2 --emit $O/pack-en2.raw | tail -12; python3 -B tools/hy41_icache.py $M $O/l-base --emit $O/pack-base.raw | tail -4
  for x in base en2; do sed -e "s/^\(PACK vj_hy41_copy 4\) .*/\1 vj_hy41_begin/" -e "s/^\(PACK vj_hy41_split_first2 [0-9]*\) .*/\1 vj_hy41_split_pick2/" -e "s/^\(PACK vj_hy41_split_pick2 8\) .*/\1 -/" $O/pack-$x.raw > $O/pack-$x.tmp; { grep -v "^PACK vj_hy41_split_" $O/pack-$x.tmp; grep "^PACK vj_hy41_split_" $O/pack-$x.tmp; } > $O/pack-$x.txt; done ;;   # split last, as in real26/pack-lin.txt
wait) g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tests/test_hy41_engram2_wait.cpp $O/obj/gguf_reader.o -o $O/test_wait; echo built wait ;;
lists) P="--param ggc-min-expand=5 --param ggc-min-heapsize=16384"
  g++ $P -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp $O/obj/gguf_reader.o -lpthread -o $O/test_lists; echo built lists ;;
arm_list) g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. tools/hy41_arm_list.cpp -o $O/arm_list; echo built arm_list ;;
esac
