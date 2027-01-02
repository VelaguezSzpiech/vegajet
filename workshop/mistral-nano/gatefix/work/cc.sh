#!/bin/sh
# cc.sh SRC_ROOT NAME OUT [extra flags]: one kernel file -> OUT.co, OUT.s (disassembly)
r=/srv/dev/opt/therock-7.12; s=$1; n=$2; o=$3; shift 3
f=$s/ops/kernels/m5n/$n.hip; [ -f $f ] || f=$s/ops/kernels/$n.hip
$r/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I$s -I$s/ops/kernels/m5n "$@" -x hip $f -o $o.hsaco && \
$r/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$o.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$o.co && rm $o.hsaco && \
$r/lib/llvm/bin/llvm-objdump -d --no-show-raw-insn $o.co > $o.s
