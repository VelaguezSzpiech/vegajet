#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Invoke under the project heavy.sh wrapper. Never execute the built engine.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
native=$(realpath "${1:?thermal90 host source tree}")
project=$(realpath "${2:?HY41 project}")
out=$(realpath -m "${3:?fresh bulk output directory}")
root=$(realpath "${DEV_BULK:?set DEV_BULK}/builds/hy41")
[[ "$out" == "$root"/* ]]
mkdir -m 700 "$out"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out"
(cd "$native" && sha256sum --quiet -c "$here/../pinned.sha256")
(cd "$project/spg/src" && sha256sum --quiet -c "$here/source.sha256")
cp -a "$native" "$out/source"
cd "$out/source"
patch --batch --fuzz=0 -p1 < "$here/../raw.patch"
python3 -B "$here/../../patch_heat.py"
python3 -B "$here/native.py" "$project" "$out"
sha256sum core/{hy41_serve,heat_frame,hy41_g_bridge,hy41_document,hy41_sessions}.hpp \
 core/hy41_sessions.cpp tools/{hy41_engine.cpp,hy41_engine_rows.inc,hy41_prompt.cpp,hy41_prompt.hpp,hy41_determinism.hpp} \
 > "$out/staged.sha256"
bash "$out/compile_g.sh" "$out/build"
sha256sum --quiet -c "$out/staged.sha256"
echo "BUILT RAM-only host $out/build/hy41_flash"
