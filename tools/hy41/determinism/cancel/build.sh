#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run under project heavy.sh. CPU-only build from the approved raw5 inputs.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
hy=$(cd "$here/../.." && pwd)
pin=$(realpath "$VEGAJET_HY41_PIN")
out=$(realpath -m "$1")
base=$(realpath "$DEV_BULK/builds/hy41")
mode=$2
[[ "$out" == "$base"/* && ! -e "$out" ]]
[[ "$mode" == candidate || "$mode" == rollback ]]
mkdir -m 700 "$out" "$out/source"
export TMPDIR="$out" PYTHONDONTWRITEBYTECODE=1
cd "$out"
cat > inputs.sha256 <<PINS
024cdd7cf494505e3a3a7621719b065ce05e6ec3f9580b65ba73ac5cae6e546d  $pin/source.tgz
01bc0a7c938f5a677cfc9c3013a2a1c91c2006a81c2d404e0aea3984e339e6b7  $hy/determinism/raw.patch
23d25cfbd61ebe6f50475d2d7f1039721020ccae032984829d664b228e70f288  $hy/compile_host.sh
c73ba10296d010adf4e56fa568c695436880be28cea08296fb8f3b68ff0a4fbf  $hy/patch_heat.py
af252c76b456d1fb698de8b345866356ee57b13632375996a8894f9e2e53ab0e  $hy/heat_frame.hpp
5961d63671d9544720037964a0fff94866dd878303cd03b86fbc0e18c310e539  $here/prefill.patch
f281e886792d44de6df9c3c9bdc8678d7a6ea3b6378be58fcadc53a9daedf363  $here/strict.py
PINS
sha256sum "$here/build.sh" "$hy/reading/final/raw5.sha256" >> inputs.sha256
sha256sum --quiet -c inputs.sha256
tar xzf "$pin/source.tgz" -C source
cd source
patch --batch --forward --fuzz=0 -p1 < "$hy/determinism/raw.patch"
python3 -B "$hy/patch_heat.py"
sha256sum --quiet -c "$hy/reading/final/raw5.sha256"
patch --batch --forward --fuzz=0 -p1 < "$here/prefill.patch"
sha256sum -c - <<PINS
61a79df4e2b8548b6c6035617efa18dd5d692c6a0b087fe588046663eb9acd21  tools/hy41_determinism.hpp
d8363be0d03ee173613fc379872fe3b648ffce3bd40732c6c4a821725923b255  tools/hy41_engine_rows.inc
PINS
if [[ "$mode" == rollback ]]; then
    patch --batch -R --fuzz=0 -p1 < "$here/prefill.patch"
    sha256sum --quiet -c "$hy/reading/final/raw5.sha256"
fi
sha256sum core/{heat_frame,hy41_serve}.hpp tools/hy41_{engine.cpp,prompt.cpp,prompt.hpp,engine_rows.inc,determinism.hpp} >../staged.sha256
bash "$hy/compile_host.sh" "$out/build"
sha256sum --quiet -c ../staged.sha256
cd "$out"
sha256sum --quiet -c inputs.sha256
if [[ "$mode" == rollback ]]; then
    echo "77ed1a090232de4c4a4e992377e7a47cf9313ba6e011380fbb9aa9ae6be6293f  build/hy41_flash" | sha256sum -c -
fi
sha256sum build/hy41_flash staged.sha256 inputs.sha256 > output.sha256
printf 'PASS %s, no device access\n' "$mode"
