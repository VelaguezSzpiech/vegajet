#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd -P)
stage=$(realpath "${1:?select striped build}")
out=$(realpath -m "${2:?fresh output directory under DEV_BULK}")
repo="${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}"
case "$out/" in "$(realpath "${DEV_BULK:?}/builds/hy41")"/*) ;; *) exit 2;; esac
mkdir "$out"
export TMPDIR="$out"
cd "$stage"
sha256sum --quiet -c runtime.sha256
cd source
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c "$here/../determinism/q5/pinned.sha256"
sha256sum "$here"/{test_striped_codec.cpp,verify_codec.sh,../determinism/q5/pinned.sha256} > "$out/sources.sha256"
"$repo/heavy.sh" clang++ -std=c++20 -O2 -Wno-ignored-attributes -Wno-unknown-attributes -Wno-psabi \
    -Wno-pass-failed -I. -DHY41_EMU -Itests/hy41_hip_emu -pthread "$here/test_striped_codec.cpp" -o "$out/check"
"$repo/heavy.sh" "$out/check" > "$out/result.log"
sha256sum --quiet -c "$out/sources.sha256"
cd "$out"
sha256sum result.log check sources.sha256 > output.sha256
cat result.log
