#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -L)
base="$DEV_BULK/builds/hy41/cert-1229-1229/slots/serve"
parent="$base/tag-host-a1"
out=$1
[[ "$(dirname "$(realpath -m "$out")")" == "$base/mixed" && "$out" == /* ]]
mkdir "$out"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out" LC_ALL=C
cd "$parent/source"
[[ -z $(find . ! -type f ! -type d -print -quit) ]]
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$out/parent-source.sha256"
cmp ../source.sha256 "$out/parent-source.sha256"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
cd "$out"
sha256sum "$here"/{source.sh,compose.py,owner.inc,reader.inc,../test_driver.cpp} \
    "$parent"/{source.sha256,verified.sha256,candidate.sha256} > inputs.sha256
cp -R "$parent/source" source
cp "$parent/guarded.py" .
chmod 0400 guarded.py
python3 -B "$here/compose.py" "$parent" > native.patch
cd source
sha256sum --quiet -c ../parent-source.sha256
patch --batch --forward --fuzz=0 -p1 < ../native.patch
patch --batch --reverse --dry-run --fuzz=0 -p1 < ../native.patch
mkdir -p ../reverse/tools/hy41/slots/serve
for f in tools/hy41/slots/{stream.hpp,serve/native_serve.inc}; do
    cp "$f" "../reverse/$f"
done
patch -d ../reverse --batch --reverse --fuzz=0 -p1 < ../native.patch
for f in tools/hy41/slots/{stream.hpp,serve/native_serve.inc}; do
    cmp "../reverse/$f" "$parent/source/$f"
done
sha256sum --quiet -c "$parent/guard.sha256"
find . -type f -print0 | sort -z | xargs -0 sha256sum > ../source.sha256
cd "$out"
sha256sum --quiet -c inputs.sha256
python3 -B - <<'PY'
from pathlib import Path
def files(name):
    return dict(line.split('  ',1)[::-1] for line in Path(name).read_text().splitlines())
prev, curr = files('parent-source.sha256'), files('source.sha256')
if (prev.keys() != curr.keys() or {s for s in prev if prev[s] != curr[s]} != {
        './tools/hy41/slots/stream.hpp','./tools/hy41/slots/serve/native_serve.inc'}):
    raise ValueError('scope changed')
PY
sha256sum test_driver.cpp native.patch source.sha256 parent-source.sha256 inputs.sha256 guarded.py > verified.sha256
sha256sum verified.sha256
echo 'PASS private source and byte-exact rollback. No devices or staging.'
