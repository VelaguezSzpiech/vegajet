#!/usr/bin/env bash
# Offline staged compile + strict gate for gfx906. Usage: build_one.sh <name> <src-rel.hip> [extra flags...]
set -euo pipefail
export HOME=$HOME
STAGE=/srv/dev-bulk/vj-ds41-swarm/w81_pi_verify_woa_chain_attn_crush/work
REPO=/srv/dev-bulk/vj-ds41-swarm/repo
HIPCC=/srv/dev/opt/therock-7.12/bin/hipcc
BUNDLER=/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler
NAME="$1"; SRC="$2"; shift 2
OUT="${3:-/dev/shm/${NAME}.hsaco}" 2>/dev/null || true
EXTRA=("$@")
mkdir -p /dev/shm/vjw81
OUT=/dev/shm/vjw81/${NAME}.hsaco
BUNDLE=/dev/shm/vjw81/${NAME}.bundle
nice -n 15 "$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
  -I "$STAGE" -I "$STAGE/ops/kernels" -I "$REPO" -I "$REPO/ops/kernels" -I "$REPO/include" \
  "${EXTRA[@]}" -o "$BUNDLE" "$SRC"
nice -n 15 "$BUNDLER" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$BUNDLE" --output="$OUT" --unbundle
rm -f "$BUNDLE"
echo "$OUT"
