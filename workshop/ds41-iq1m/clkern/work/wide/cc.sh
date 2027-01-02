#!/bin/bash
# cc.sh SRC NAME FLAGS: compile, unbundle, resources
S=/srv/dev/projects/ds41-iq1m/clkern/src; C=/opt/rocm-6.4.1; s=$1 n=$2; shift 2; export TMPDIR=/srv/dev/projects/ds41-iq1m/clkern/work/tmp
$C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include -I$S/ops/kernels "$@" -o $n.b $s 2>&1 | grep -E 'error|warning: v' | head; $C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$n.b --output=$n.hsaco --unbundle; rm -f $n.b
$C/lib/llvm/bin/llvm-readelf --notes $n.hsaco | grep -E '\.(name|vgpr_c|sgpr_c|vgpr_s|group_seg|private_seg)' | grep -v 'name: *a$' | tr -s ' ' | tr '\n' ' '; echo
