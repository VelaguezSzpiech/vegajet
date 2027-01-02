#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/attn/src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
R=/opt/rocm-6.4.1; export PATH=$R/llvm/bin:$PATH
D=$O/mod/slice; mkdir -p $D
if [ "$1" = cpu ]; then
 export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
 test -f "${HY41_PART1%/*}/VERIFIED-PART1"
 clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -DHY41_REAL_PROBE -Itests/hy41_hip_emu -I. -o $O/slice_cpu tools/hy41_slice_probe.cpp tests/hy41_slice_control.cpp $O/obj/gguf_reader.o -pthread -Wno-everything
 nice -n 19 ionice -c3 stdbuf -oL $O/slice_cpu $D
else
 G=$O/cmake/generated
 test $G/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt
 test $O/obj/hsaco_gate.o -nt $G/hsaco_gates.inc
 g++ -std=c++20 -O2 -w -ffp-contract=off -I. -I$G -Iinclude -I/usr/include/libdrm -D__HIP_PLATFORM_AMD__ -isystem $R/include tools/hy41_slice_probe.cpp $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -L$R/lib -lamdhip64 -Wl,-rpath,$R/lib -lpthread -ldl -o $O/slice_gpu
 cp $O/mod/n3/vj_kfd_base.hsaco $D/
 for k in step slice; do
   test $O/vj_hy41_$k.hsaco -nt ops/kernels/vj_hy41_$k.hip
   cp $O/vj_hy41_$k.hsaco $D/
   if [ "$k" = slice ]; then python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src ops/kernels/vj_hy41_$k.hip $D/vj_hy41_$k.hsaco; fi
 done
 g++ -std=c++20 -O1 -I. -I$G ../work/gatecheck.cpp $O/obj/{hsaco_gate,grid_planner,vram_planner,hsaco_bundle}.o -o $O/slice_check
 cd $D
 $O/slice_check *.hsaco
 for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
fi
