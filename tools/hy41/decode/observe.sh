#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# A whole-model diagnostic, never eligible for a timing claim.
set -euo pipefail
base=$1
out=$2
[[ $out == /srv/dev-bulk/builds/hy41/* && ! -e "$out" && "$(cat "$base/candidate")" == D01_D02 ]]
here=$(cd "$(dirname "$0")" && pwd)
(cd "$base"; sha256sum --quiet -c output.sha256; sha256sum --quiet -c inputs.sha256)
mkdir -m 700 "$out"
cd "$out"
export TMPDIR="$out"
cp "$base/inputs.sha256" inputs.sha256
sha256sum "$here"/observe.{sh,py} >> inputs.sha256
mkdir src
tar xzf "$VEGAJET_HY41_PIN/source.tgz" -C src
cd src
apply_exact() { patch --batch --forward --fuzz=0 -p1 < "$1"; }
apply_exact "$here/../determinism/raw.patch"
python3 -B "$here/../patch_heat.py"
python3 -B "$here/../thermal/pulse.py" "$PWD" ../guarded.py
apply_exact "$here/D01-copy-index.patch"
apply_exact "$here/D02-deep-screen.patch"
apply_exact "$here/module/opt-in.patch"
sha256sum --quiet -c "$base/thermal.sha256"
cp "$base/thermal.sha256" ../
cmp tools/hy41_engine_rows.inc "$base/src/tools/hy41_engine_rows.inc"
python3 -B "$here/observe.py" tools/hy41_engine_rows.inc
diff -u --label a/tools/hy41_engine_rows.inc --label b/tools/hy41_engine_rows.inc "$base/src/tools/hy41_engine_rows.inc" tools/hy41_engine_rows.inc >../observe.patch || test $? = 1
patch --dry-run --batch -R --fuzz=0 -p1 <../observe.patch
cp "$base/vj_hy41_d02.hsaco" ../
bash "$here/../compile_host.sh" "$out/build"
cd "$out"
printf 'D01_D02_AUDIT\n' > candidate
sha256sum --quiet -c inputs.sha256
sha256sum build/hy41_flash candidate inputs.sha256 vj_hy41_d02.hsaco observe.patch guarded.py thermal.sha256 >output.sha256
echo 'PASS isolated instrumented control and D01/D02 crossover host'
