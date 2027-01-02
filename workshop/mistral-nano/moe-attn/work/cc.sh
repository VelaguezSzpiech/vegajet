#!/bin/sh
# compile one m5n device source to a gfx906 code object: cc.sh name
set -e
R=/srv/dev/opt/therock-7.12
S=/srv/dev-bulk/builds/m5n/moe-attn/src/ops/kernels/m5n
B=/srv/dev-bulk/builds/m5n/moe-attn/work/build
C=$R/llvm/bin/clang++; [ -x $C ] || C=$R/lib/llvm/bin/clang++
$C -x hip --offload-arch=gfx906 --offload-device-only --no-gpu-bundle-output --rocm-path=$R -O3 -ffp-contract=off -I $S $S/$1.hip -o $B/$1.hsaco
ls -l $B/$1.hsaco
