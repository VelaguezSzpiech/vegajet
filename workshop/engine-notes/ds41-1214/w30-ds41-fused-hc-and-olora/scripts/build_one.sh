#!/usr/bin/env bash
# Offline compile of one w30 kernel to a gfx906 code object. Never touches a GPU.
# usage: build_one.sh SRC.hip OUT_DIR NAME [extra -D flags...]
set -euo pipefail
SRC=$1; OUT=$2; NAME=$3; shift 3
R=/srv/dev/opt/therock-7.12
LLVM=$R/lib/llvm/bin
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$OUT"
nice -n 10 "$R/bin/hipcc" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
  -Wno-pragma-once-outside-header -I "$HERE/../src" "$@" \
  -o "$OUT/$NAME.bundle" "$SRC" > "$OUT/$NAME.cc.log" 2>&1 || { echo "COMPILE FAILED: $NAME"; tail -30 "$OUT/$NAME.cc.log"; exit 1; }
"$LLVM/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input="$OUT/$NAME.bundle" --output="$OUT/$NAME.hsaco" --unbundle
"$LLVM/llvm-objdump" -d --mcpu=gfx906 "$OUT/$NAME.hsaco" > "$OUT/$NAME.s"
echo "built $OUT/$NAME.hsaco"
