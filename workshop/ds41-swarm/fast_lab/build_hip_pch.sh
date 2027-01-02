#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# build_hip_pch.sh -- build the real-header gfx906 device PCH into /dev/shm/vj_gfx906.pch.
#
# ROCm 7.12 clang-22 no longer exposes the historical `-x hip-header` driver language, and the
# HIP device-only driver still runs the device-link action for `-x hip -c`. We therefore ask the
# real clang++ driver for its exact gfx906 device cc1 command (`-###`), then run that same cc1
# invocation with `-emit-pch` instead of `-emit-obj`. Every include path, HIP wrapper,
# __clang_hip_runtime_wrapper.h, -target-cpu gfx906 and predefined macro comes from the real
# ROCm 7.12 clang++ driver -- no fabricated bare prelude.
#
# Usage: build_hip_pch.sh [--out PATH] [--header PATH] [--quiet]
set -euo pipefail
export HOME="${HOME:-$HOME}"

CLANGXX=/srv/dev/opt/therock-7.12/lib/llvm/bin/clang++
ROCM_INC=/srv/dev/opt/therock-7.12/include
HIPCC=/srv/dev/opt/therock-7.12/bin/hipcc
BUNDLER=/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

OUT=/dev/shm/vj_gfx906.pch
HEADER="$HERE/vj_pch_header.hpp"
QUIET=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out) OUT="$2"; shift 2 ;;
        --header) HEADER="$2"; shift 2 ;;
        --quiet) QUIET=1; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "build_hip_pch.sh: unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -x "$CLANGXX" ] || { echo "build_hip_pch.sh: missing $CLANGXX" >&2; exit 1; }
[ -x "$HIPCC" ] || { echo "build_hip_pch.sh: missing $HIPCC" >&2; exit 1; }
[ -x "$BUNDLER" ] || { echo "build_hip_pch.sh: missing $BUNDLER" >&2; exit 1; }
[ -f "$HEADER" ] || { echo "build_hip_pch.sh: missing header $HEADER" >&2; exit 1; }

mkdir -p "$(dirname "$OUT")"
TMP=$(mktemp -d /dev/shm/vjpch_build.XXXXXX 2>/dev/null || mktemp -d "${TMPDIR:-/tmp}/vjpch_build.XXXXXX")
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

t0=$(date +%s%3N)

# 1. Ask the real clang++ driver for its exact gfx906 device-only cc1 command line.
"$CLANGXX" -x hip --offload-arch=gfx906 --cuda-device-only -O3 -fuse-cuid=none \
    -I"$ROCM_INC" -### "$HEADER" -o "$TMP/probe.o" \
    > "$TMP/driver_commands.txt" 2>&1

# 2. Extract the amdgcn cc1 invocation, swap -emit-obj -> -emit-pch, retarget -o, and execute it.
python3 - "$TMP/driver_commands.txt" "$TMP/vj_gfx906.pch" "$CLANGXX" <<'PY'
import shlex, subprocess, sys
cmds_path, out_pch, driver = sys.argv[1], sys.argv[2], sys.argv[3]
with open(cmds_path, "r", encoding="utf-8", errors="replace") as fh:
    text = fh.read()
cc1 = None
for raw in text.splitlines():
    raw = raw.strip()
    if not raw.startswith("\""):
        continue
    try:
        argv = shlex.split(raw)
    except ValueError:
        continue
    if len(argv) > 2 and argv[1] == "-cc1" and "amdgcn-amd-amdhsa" in argv:
        cc1 = argv
        break
if not cc1:
    sys.stderr.write("build_hip_pch.sh: could not parse clang++ device cc1 command\n" + text + "\n")
    sys.exit(1)
# Prefer the concrete clang-22 binary (argv[0]) so we invoke cc1 directly, no driver actions.
clang_bin = cc1[0]
if not clang_bin or not clang_bin.startswith("/"):
    clang_bin = driver
emitted = False
out_rewritten = False
i = 1  # skip argv[0]; we already substituted clang_bin
new = [clang_bin]
while i < len(cc1):
    tok = cc1[i]
    if tok == "-emit-obj":
        new.append("-emit-pch")
        emitted = True
        i += 1
        continue
    if tok == "-o" and i + 1 < len(cc1):
        new.extend(["-o", out_pch])
        out_rewritten = True
        i += 2
        continue
    new.append(tok)
    i += 1
if not emitted:
    new.append("-emit-pch")
if not out_rewritten:
    new.extend(["-o", out_pch])
# Remove any accidental -cuid=... (fuse-cuid=none should already have removed it).
new = [t for t in new if not t.startswith("-cuid=")]
p = subprocess.run(new, capture_output=True, text=True)
if p.returncode != 0:
    sys.stderr.write(p.stdout)
    sys.stderr.write(p.stderr)
    sys.exit(p.returncode)
PY

[ -s "$TMP/vj_gfx906.pch" ] || { echo "build_hip_pch.sh: PCH was not produced" >&2; exit 1; }
mv -f "$TMP/vj_gfx906.pch" "$OUT"
t1=$(date +%s%3N)
PCH_BYTES=$(stat -c%s "$OUT")
if [ "$QUIET" -eq 0 ]; then
    echo "[build_hip_pch] built $OUT (${PCH_BYTES} bytes, $((t1-t0))ms)"
fi

# 3. Verify the PCH actually compiles a real gfx906 <hip/hip_runtime.h> .hip -> ELF .hsaco.
cat > "$TMP/pch_verify.hip" <<'EOF'
#include <hip/hip_runtime.h>
#include <cstdint>
extern "C" __global__ __launch_bounds__(64, 6)
void vj_pch_verify(const float* __restrict__ in, float* __restrict__ out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 2.0f + static_cast<float>(threadIdx.x & 63u);
}
EOF
t2=$(date +%s%3N)
"$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
    -include-pch "$OUT" -o "$TMP/verify.bundle" "$TMP/pch_verify.hip"
"$BUNDLER" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input="$TMP/verify.bundle" --output="$TMP/verify.hsaco" --unbundle
head -c 4 "$TMP/verify.hsaco" | od -An -tx1 | grep -q "7f 45 4c 46" || {
    echo "build_hip_pch.sh: verify output is not an ELF hsaco" >&2; exit 1;
}
"$CLANGXX" --version >/dev/null 2>&1 || true
OBJDUMP=/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump
"$OBJDUMP" -d --mcpu=gfx906 "$TMP/verify.hsaco" > "$TMP/verify.dis"
grep -q "<vj_pch_verify>:" "$TMP/verify.dis" || {
    echo "build_hip_pch.sh: gfx906 disassembly missing vj_pch_verify" >&2; exit 1;
}
t3=$(date +%s%3N)
if [ "$QUIET" -eq 0 ]; then
    echo "[build_hip_pch] verify OK: gfx906 .hip -> .hsaco ($((t3-t2))ms, PCH total $((t3-t0))ms)"
fi
