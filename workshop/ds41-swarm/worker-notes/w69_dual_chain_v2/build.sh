#!/bin/bash
set -euo pipefail
SRC=${1:?source}
OUT=${2:?outbase}
ROOT=/srv/dev-bulk/vj-ds41-swarm/repo
HIPCC=/srv/dev/opt/therock-7.12/bin/hipcc
BUNDLER=/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler
mkdir -p "$(dirname "$OUT")"
nice -n 15 "$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$ROOT" -o "$OUT.bundle" "$SRC"
"$BUNDLER" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$OUT.bundle" --output="$OUT.hsaco" --unbundle
