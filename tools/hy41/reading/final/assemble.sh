#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU only, run under the project's heavy.sh. Produce a disposable reader arm
# or an inverse-patched rebuild. Neither mode deploys or starts the host.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
hy=$(cd "$here/../.." && pwd)
pin=$(realpath "${VEGAJET_HY41_PIN:?select the pinned thermal90 install}")
out=$(realpath -m "${1:?fresh absolute output}")
root=$(realpath "${DEV_BULK:?select the build volume}/builds/hy41")
mode=${2:-candidate}
[[ "$out" == "$root"/* && ! -e "$out" && "$out" != "$pin" ]]
case "$mode" in candidate|rollback|prepare) ;; *) echo "candidate, rollback or prepare" >&2; exit 2;; esac
mkdir -m 700 "$out" "$out/source"
export TMPDIR="$out" PYTHONDONTWRITEBYTECODE=1
cd "$out"
cat > inputs.sha256 <<PINS
024cdd7cf494505e3a3a7621719b065ce05e6ec3f9580b65ba73ac5cae6e546d  $pin/source.tgz
01bc0a7c938f5a677cfc9c3013a2a1c91c2006a81c2d404e0aea3984e339e6b7  $hy/determinism/raw.patch
23d25cfbd61ebe6f50475d2d7f1039721020ccae032984829d664b228e70f288  $hy/compile_host.sh
c73ba10296d010adf4e56fa568c695436880be28cea08296fb8f3b68ff0a4fbf  $hy/patch_heat.py
af252c76b456d1fb698de8b345866356ee57b13632375996a8894f9e2e53ab0e  $hy/heat_frame.hpp
PINS
sha256sum "$here"/{assemble.sh,raw5.sha256,reader_cut.hpp,reader_cut.patch} >> inputs.sha256
sha256sum --quiet -c inputs.sha256
tar xzf "$pin/source.tgz" -C source
cd source
patch --batch --forward --fuzz=0 -p1 < "$hy/determinism/raw.patch"
python3 -B "$hy/patch_heat.py"
sha256sum --quiet -c "$here/raw5.sha256"
test ! -e tools/hy41_reader_cut.hpp
cp "$here/reader_cut.hpp" tools/hy41_reader_cut.hpp
patch --batch --forward --fuzz=0 -p1 < "$here/reader_cut.patch"
if [[ "$mode" == rollback ]]; then
    patch --batch -R --fuzz=0 -p1 < "$here/reader_cut.patch"
    mv tools/hy41_reader_cut.hpp ../uninstalled.hpp
    sha256sum --quiet -c "$here/raw5.sha256"
fi
sha256sum core/{heat_frame,hy41_serve}.hpp tools/hy41_{engine.cpp,prompt.cpp,prompt.hpp,engine_rows.inc,determinism.hpp} >../staged.sha256
if [[ "$mode" != rollback ]]; then
    sha256sum tools/hy41_reader_cut.hpp >>../staged.sha256
    cmp tools/hy41_reader_cut.hpp "$here/reader_cut.hpp"
fi
if [[ "$mode" != prepare ]]; then
    bash "$hy/compile_host.sh" "$out/build"
fi
sha256sum --quiet -c ../staged.sha256
cd "$out"
sha256sum --quiet -c inputs.sha256
if [[ "$mode" == rollback ]]; then
    echo "77ed1a090232de4c4a4e992377e7a47cf9313ba6e011380fbb9aa9ae6be6293f  build/hy41_flash" | sha256sum -c -
fi
if [[ "$mode" != prepare ]]; then
    sha256sum build/hy41_flash staged.sha256 inputs.sha256 > output.sha256
fi
printf 'PASS %s, no device access\n' "$mode"
