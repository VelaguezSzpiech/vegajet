#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/math/src
B=/srv/dev-bulk/builds/hy41/math
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH TMPDIR=$B
F="-std=c++20 -O2 -I. -Iinclude -I$B/cmake/generated -ffunction-sections -fdata-sections -pthread"
case $1 in
obj) cmake -S . -B $B/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
for f in kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner; do
 [ $B/$f.o -nt core/$f.cpp ] && [ $B/$f.o -nt $B/cmake/generated/hsaco_gates.inc ] || g++ $F -c core/$f.cpp -o $B/$f.o
done
bash ../work/build.sh probe
cd $B; nice -n19 ionice -c3 ./probe --prepare /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001* 5515968;;
probe) g++ $F -march=native -ffp-contract=off tools/hy41_head_probe.cpp $B/*.o -Wl,--gc-sections -o $B/probe;;
emu) for n in 4 8; do g++ $F -march=native -ffp-contract=off -DHY41_EMU -DVJ_HEAD_WAVES=$n -w tests/test_hy41_head_emu.cpp -o $B/e$n; $B/e$n; done
for n in 4 8; do nice -n19 ionice -c3 $B/e$n /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001* 5515968 748104448 3 $B/x.bin; done;;
hs) hs(){ n=$1; s=ops/kernels/$2.hip; shift 2
hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 "$@" -o $B/$n.bundle $s
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$B/$n.bundle --output=$B/$n.hsaco --unbundle
llvm-objdump -d $B/$n.hsaco > $B/$n.isa
python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src $s $B/$n.hsaco || rc=1
}; rc=0
hs pick vj_hy41_head_screen -DVJ_PICK_ONLY
for n in 4 8; do hs s$n vj_hy41_head_screen -DVJ_SCREEN_ONLY -DVJ_HEAD_WAVES=$n -Dvj_hy41_head_screen=vj_hy41_head_screen$n; done
hs h1 vj_hy41_q8_row1 -DVJ_HY_FMTS=2 -DVJ_HY_VGPR=48 -DVJ_HY_NAME=vj_hy41_q8_row1_nb12
hs base vj_kfd_base
(cd $B; for f in *.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >SHA256SUMS); exit $rc;;
esac
