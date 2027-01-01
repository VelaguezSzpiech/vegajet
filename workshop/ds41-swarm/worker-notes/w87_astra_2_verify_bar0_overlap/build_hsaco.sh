#!/bin/bash
# usage: build_hsaco.sh <srcroot> <file.hip> <out.hsaco>
set -e
S=$1; F=$2; O=$3; T=$(mktemp -d)
nice -n 15 /srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$S" -o $T/b.o "$S/ops/kernels/$F"
B=/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler
$B --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$T/b.o --output=$O --unbundle
rm -rf $T
