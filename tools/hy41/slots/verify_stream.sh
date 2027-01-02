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
cd "$stage/source"
sha256sum --quiet -c ../candidate.sha256
sha256sum "$here"/{test_stream.cpp,stream.hpp,stream_wire.hpp,verify_stream.sh} core/hy41_layout.hpp > "$out/sources.sha256"
for mode in opt san; do
    extra=(-O2)
    if [[ $mode == san ]]; then
        extra=(-g1 -O0 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    fi
    "$repo/heavy.sh" g++ -std=c++20 -Wall -Wextra -Werror -pedantic -isystem . "${extra[@]}" \
        "$here/test_stream.cpp" -pthread -o "$out/check-$mode"
    export ASAN_OPTIONS=quarantine_size_mb=16:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1
    "$repo/light.sh" "$out/check-$mode" > "$out/$mode.log"
    grep '^PASS ' "$out/$mode.log"
done
cmp "$out/opt.log" "$out/san.log"
sha256sum --quiet -c "$out/sources.sha256"
cd "$out"
sha256sum *.log check-* sources.sha256 > output.sha256
