#!/usr/bin/env bash
# usage: hsaco_build.sh TOOL(therock|rocm641) SRC.hip OUT_BASENAME_DIR NAME [extra -D flags...]
# Offline compile only: hipcc --genco --offload-arch=gfx906 -O3, unbundle, disassemble. Never touches a GPU.
set -euo pipefail
TOOL=$1; SRC=$2; OUT=$3; NAME=$4; shift 4
if [ "$TOOL" = therock ]; then R=${VJ_THEROCK:-${VEGAJET_ROCM_PATH:-/opt/therock-7.12}}; else R=/opt/rocm; fi
LLVM=$R/lib/llvm/bin
mkdir -p "$OUT"
nice -n 10 "$R/bin/hipcc" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I "$(dirname "$SRC")" -Wno-pragma-once-outside-header \
  "$@" -o "$OUT/$NAME.bundle" "$SRC" > "$OUT/$NAME.cc.log" 2>&1
"$LLVM/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$OUT/$NAME.bundle" --output="$OUT/$NAME.hsaco" --unbundle
"$LLVM/llvm-objdump" -d --mcpu=gfx906 "$OUT/$NAME.hsaco" > "$OUT/$NAME.s"
