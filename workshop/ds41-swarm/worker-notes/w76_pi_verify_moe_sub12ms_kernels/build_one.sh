#!/bin/bash
# usage: build_one.sh <name> <src> <out_dir> [extra hipcc flags...]
set -euo pipefail
export TMPDIR="$PWD/tmp"
T=/srv/dev/opt/therock-7.12
R=/srv/dev/bulk-placeholder
R=/srv/dev-bulk/vj-ds41-swarm/repo
W=$PWD
name=$1; src=$2; out=$3; shift 3
mkdir -p "$out" tmp
nice -n 15 $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
  -I "$W/stage" -I "$R" -I "$R/ops/kernels" -I "$R/include" \
  "$@" -o "tmp/$name.bundle" "$src"
$T/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input="tmp/$name.bundle" --output="$out/$name.hsaco" --unbundle
rm -f "tmp/$name.bundle"
