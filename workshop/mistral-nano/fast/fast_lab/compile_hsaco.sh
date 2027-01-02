#!/usr/bin/env bash
# Fast 1.5-second zero-CMake experimental .hip -> .hsaco compiler + strict ISA gate.
# Never modifies CMakeLists.txt or hsaco_manifest.cmake (eliminates 278-target rebuild cascade).
# Usage: compile_hsaco.sh <src.hip> <out.hsaco> [--max-vgpr N] [--kernarg-map FILE] [-- ExtraHipccFlags...]
set -euo pipefail
export HOME=$HOME

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <src.hip> <out.hsaco> [--max-vgpr N] [--kernarg-map FILE] [-- extra_hipcc_flags...]" >&2
    exit 2
fi

SRC="$1"; shift
OUT="$1"; shift
MAX_VGPR=40
KERNARG_MAP=""
EXTRA_FLAGS=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        --max-vgpr) MAX_VGPR="$2"; shift 2 ;;
        --kernarg-map) KERNARG_MAP="$2"; shift 2 ;;
        --) shift; EXTRA_FLAGS+=("$@"); break ;;
        *) EXTRA_FLAGS+=("$1"); shift ;;
    esac
done

REPO=/srv/dev/projects/m5n-fast
export VJ_THEROCK=/srv/dev/opt/therock-7.12
export TMPDIR=/srv/dev-bulk/builds/m5n/fast/fast_lab/tmp
export PYTHONDONTWRITEBYTECODE=1
HIPCC=/srv/dev/opt/therock-7.12/bin/hipcc
BUNDLER=/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler
[ -x "$BUNDLER" ] || BUNDLER=/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler

mkdir -p "$(dirname "$OUT")"
BUNDLE="${OUT%.hsaco}.bundle"

t0=$(date +%s%3N)
nice -n 15 "$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
    -I "$REPO" -I "$REPO/ops/kernels" -I "$REPO/include" -I "$REPO/ops/kernels/m5n" \
    "${EXTRA_FLAGS[@]}" \
    -o "$BUNDLE" "$SRC"

nice -n 15 "$BUNDLER" --type=o \
    --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input="$BUNDLE" --output="$OUT" --unbundle
rm -f "$BUNDLE"
t1=$(date +%s%3N)

GATE_ARGS=(--max-vgpr "$MAX_VGPR" --src "$SRC")
if [ -n "$KERNARG_MAP" ]; then
    GATE_ARGS+=(--kernarg-map "$KERNARG_MAP")
fi

# 1. Hard fail-closed strict gate (NEVER pass --audit here, which is diagnostic-only!)
python3 "$REPO/tools/vj_strict_gate.py" "${GATE_ARGS[@]}" "$OUT"
# 2. Diagnostic ISA audit (x4/wait, load-use distance, drain hazards)
python3 "$REPO/tools/vj_strict_gate.py" --max-vgpr "$MAX_VGPR" --audit "$OUT" || true
t2=$(date +%s%3N)
echo "[compile_hsaco] OK: $OUT (compile=$((t1-t0))ms gate=$((t2-t1))ms)"
