#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Build the four-way Q8 diagnostic from the pinned two-slot source, offline.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
base=$(realpath "${1:?select the raw-v2 build}")
out=$(realpath -m "${2:?fresh output directory under DEV_BULK}")
repo="${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}"
case "$out/" in "$(realpath "${DEV_BULK:?}/builds/hy41")"/*) ;; *) exit 2;; esac
mkdir "$out"
export TMPDIR="$out"
cd "$base"
printf '%s  %s\n' 577747cabbe78f2895af0af44ab869727108a532acb183cb8063d11c62534739 runtime.sha256 \
 f6cc2a77800e169afc311b556bd7a75c73bd4c30705684c16e9c402f67425011 candidate.sha256 \
 34a6d814e4700a5bf0ab8f47975d9412ec5a3a5bcd6480f4d882175f07dfdcb7 inputs.sha256 \
 d5a7b78138a482813f987ed37c8ad6f630e8bf35744d0a9dca0f76644e799d99 guard.sha256 | sha256sum -c -
sha256sum --quiet -c runtime.sha256
sha256sum --quiet -c inputs.sha256
(cd source; sha256sum --quiet -c ../candidate.sha256; sha256sum --quiet -c ../guard.sha256)
cd "$out"
sha256sum "$here"/{striped.patch,striped.hpp,build_striped.sh,../compile_host.sh} "$base"/{runtime,inputs,candidate,guard}.sha256 > inputs.sha256
cp -R "$base/source" source
cp "$base/guard.sha256" .
cd source
patch --batch --forward --fuzz=0 -p1 < "$here/striped.patch"
cp "$here/striped.hpp" tools/hy41/slots/
# Verify reversal restores every byte of the incoming source, including
# existing native diagnostics and the heat heartbeat.
mkdir -p ../reverse/tools/hy41/slots
cp tools/{hy41_engine.cpp,hy41_engine_rows.inc} ../reverse/tools/
cp tools/hy41/slots/{bounded.hpp,native_run.inc} ../reverse/tools/hy41/slots/
patch -d ../reverse --batch --reverse --fuzz=0 -p1 < "$here/striped.patch"
for f in tools/hy41_engine.cpp tools/hy41_engine_rows.inc tools/hy41/slots/{bounded.hpp,native_run.inc}; do
    cmp "../reverse/$f" "$base/source/$f"
done
sha256sum --quiet -c ../guard.sha256
sha256sum tools/{hy41_engine.cpp,hy41_engine_rows.inc} core/hy41_rows_step.hpp tools/hy41/slots/* > ../candidate.sha256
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
