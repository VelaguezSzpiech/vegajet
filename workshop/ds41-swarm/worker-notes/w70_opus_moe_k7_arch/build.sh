#!/bin/bash
# Build a raw_k7 candidate from ./src (or $1) and run the strict gate + audit. Offline only.
set -euo pipefail
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
W=/srv/dev-bulk/vj-ds41-swarm/w70_opus_moe_k7_arch
R=/srv/dev-bulk/vj-ds41-swarm/repo
H=/srv/dev/opt/therock-7.12
SRC=${1:-$W/src}; OUT=${2:-$W/build/vj_ds41_raw_k7.hsaco}; shift 2 2>/dev/null || true
mkdir -p "$(dirname "$OUT")"
$H/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$R" -DVJ_DS41_K7_V2_BUILD=1 -DVJ_DS41_RAW_K7=1 "$@" \
  -o "${OUT%.hsaco}.bundle" "$SRC/vj_ds41_k7_v3.hip"
$H/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="${OUT%.hsaco}.bundle" --output="$OUT" --unbundle
rm -f "${OUT%.hsaco}.bundle"
$H/llvm/bin/llvm-objdump -d --no-show-raw-insn "$OUT" > "${OUT%.hsaco}.s"
python3 $R/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $R/build-gpu --abi-header $R/ops/kernels/vj_ds41_k7_v3.hpp \
  --src $R/ops/kernels/vj_ds41_k7_moe.hip --src "$SRC/vj_ds41_k7_v3.hip" --src "$SRC/vj_ds41_raw_k7.hiph" "$OUT" | tail -5
python3 $R/tools/vj_strict_gate.py --max-vgpr 40 --audit "$OUT" | grep -E "^kernel|^vj_" 
