#!/bin/bash
set -euo pipefail
out=$(dirname "$(realpath "$0")")
export TMPDIR="$out"
export W=$(realpath "$out/../..")
export S=$(realpath "$W/../../src")
export T="$S/tools/m5n"
B=$(realpath "$W/../ten100.xSt4H2")
cd "$out"
r=/srv/dev/opt/therock-7.12
"$r/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$S" -DM5N_LONG_SWARM -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_PACKED -DM5N_WAVE_SPLIT -DM5N_LOAD_SSE2 -I"$S/ops/kernels/m5n" -x hip "$W/lex/lexical.hip" -o lexical.hsaco
"$r/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input=lexical.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=lexical.co
python3 -IB "$S/tools/vj_strict_gate.py" --max-vgpr 48 --src "$W/lex/lexical.hip" --kernarg-map "$W/lex/abi.txt" lexical.co
sha256sum lexical.co
cmp lexical.co "$W/lex/lexical.co"
cmp lexical.co "$W/wordset/long20_lexical.co"
cd "$B"
sed 's#"\$W/words" \\#"$TMPDIR/words" \\#' "$W/bwords" >"$out/words-build"
grep -q -F -- '-o "$TMPDIR/words"' "$out/words-build"
if grep -q -F -- '-o "$W/words"' "$out/words-build"; then exit 1;fi
bash "$out/words-build" >"$out/words.log" 2>&1
sha256sum "$out/words"
cmp "$out/words" "$W/words"

