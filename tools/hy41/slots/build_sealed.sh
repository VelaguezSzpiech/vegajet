#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Isolated hotfix on the first striped build. The frozen two-slot path and
# the first striped audit remain independently reproducible.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -L)
base=$(realpath "${1:?select stripes-v1}")
out=$(realpath -m "${2:?fresh output directory under DEV_BULK}")
repo="${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}"
case "$out/" in "$(realpath "${DEV_BULK:?}/builds/hy41")"/*) ;; *) exit 2;; esac
mkdir "$out"
export TMPDIR="$out"
cd "$base"
printf '%s  %s\n' 0352d037da4ae10f56c1fa000607bafbde6c9fc3360b28f0b255ab40c990d3d2 runtime.sha256 \
 29222d793c2e94fcb73e07e49d8990a7418e8fa621695141082ef27e7fab7674 candidate.sha256 \
 ca3954eea38cc2f99e35f0fcad6599a13ae4db7487cb4d19857ea0a6f8d2102b inputs.sha256 \
 d5a7b78138a482813f987ed37c8ad6f630e8bf35744d0a9dca0f76644e799d99 guard.sha256 | sha256sum -c -
sha256sum --quiet -c runtime.sha256
sha256sum --quiet -c inputs.sha256
(cd source; sha256sum --quiet -c ../candidate.sha256; sha256sum --quiet -c ../guard.sha256)
cd "$out"
sha256sum "$here"/{sealed-stripes.patch,stripe_roles.inc,build_sealed.sh,../compile_host.sh} "$base"/{runtime,inputs,candidate,guard}.sha256 > inputs.sha256
cp -R "$base/source" source
cp "$base/guard.sha256" .
cd source
patch --batch --forward --fuzz=0 -p1 < "$here/sealed-stripes.patch"
cp "$here/stripe_roles.inc" tools/hy41/slots/
mkdir -p ../reverse/{tools/hy41/slots,core}
files=(tools/hy41_engine.cpp tools/hy41_engine_rows.inc tools/hy41/slots/{striped.hpp,native_run.inc} core/hy41_synth_guard.hpp)
for f in "${files[@]}"; do cp "$f" "../reverse/$f"; done
patch -d ../reverse --batch --reverse --fuzz=0 -p1 < "$here/sealed-stripes.patch"
for f in "${files[@]}"; do cmp "../reverse/$f" "$base/source/$f"; done
sha256sum --quiet -c ../guard.sha256
sha256sum tools/{hy41_engine.cpp,hy41_engine_rows.inc} core/{hy41_rows_step.hpp,hy41_synth_guard.hpp} tools/hy41/slots/* > ../candidate.sha256
"$repo/heavy.sh" bash "$here/../compile_host.sh" "$out/build"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
cd "$out"
sha256sum --quiet -c inputs.sha256
sha256sum build/hy41_flash > runtime.sha256
tail -n +2 "$base/runtime.sha256" >> runtime.sha256
sha256sum --quiet -c runtime.sha256
head -1 runtime.sha256
sha256sum runtime.sha256
echo 'PASS offline four-slot build only. No launcher, runtime or deployment approval.'
