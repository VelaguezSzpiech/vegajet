#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/math/src
B=/srv/dev-bulk/builds/hy41/math/pool; mkdir -p $B
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH TMPDIR=$B
s=ops/kernels/vj_hy41_pool4.hip
hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -I. -fuse-cuid=none -std=c++17 -o $B/p.bundle $s
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$B/p.bundle --output=$B/p.hsaco --unbundle
llvm-objdump -d $B/p.hsaco > $B/p.isa
rc=0; python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src $s $B/p.hsaco || rc=1
(cd $B; f=p.hsaco; echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f" > SHA256SUMS)
g++ -std=c++20 -O1 -march=native -ffp-contract=off -DHY41_EMU -w -I. tests/test_hy41_pool4.cpp -o $B/emu
$B/emu $B/in.bin
exit $rc
