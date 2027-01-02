#!/bin/bash
# l2test.sh lists|kernel|engine   CPU checks and build of the arm form @l2test (lists: light.sh, kernel: light.sh, engine: heavy.sh)
set -e; cd /srv/dev/projects/hy41-flash/plain2/src; T=/srv/dev-bulk/builds/hy41/plain2/l2test; mkdir -p $T/mod $T/obj; export TMPDIR=$T; S=/srv/dev-bulk/builds/hy41/synth/real26
P="--param ggc-min-expand=5 --param ggc-min-heapsize=16384"; I="-I. -I$T/cmake/generated -Iinclude -I/usr/include/libdrm"
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@ahead
case $1 in
lists) g++ $P -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $T/test_lists -lpthread; exec timeout 1500 $T/test_lists $W $B@l2test,$B@l2test1,$B@l2test2 --direct --upto ${UPTO:-1300};;
kernel) R=/opt/rocm-6.4.1; export ROCM_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH; n=vj_hy41_warm
  hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -x hip ops/kernels/$n.hip -o $T/b; clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$T/b --output=$T/$n.hsaco
  llvm-readelf --notes $T/$n.hsaco | grep -E 'vgpr_count|spill|private_segment_fixed'; llvm-objdump -d $T/$n.hsaco > $T/$n.isa; grep -cE "store|atomic" $T/$n.isa || true
  python3 -B tools/vj_strict_gate.py --max-vgpr 64 --src ops/kernels/$n.hip $T/$n.hsaco;;
engine) rm -f $T/hy41_engine; cmake -S . -B $T/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do g++ $P -std=c++20 -O2 -w $I -c core/$f.cpp -o $T/obj/$f.o; done
  g++ $P -std=c++20 -O2 -w $I -c tools/hy41_engine.cpp -o $T/obj/hy41_engine.o; g++ $T/obj/*.o -o $T/hy41_engine -lpthread -ldl
  cp $S/mod/*.hsaco $T/mod/; cp $T/vj_hy41_warm.hsaco $T/mod/; (cd $T/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS); awk '{print $1}' $S/mod/SHA256SUMS | grep -vFf <(awk '{print $1}' $T/mod/SHA256SUMS) | wc -l; echo engine built;;
esac
