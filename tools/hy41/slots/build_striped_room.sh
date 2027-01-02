#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
stage=$(realpath "${1:?select striped build}")
out=$(realpath -m "${2:?fresh output directory under DEV_BULK}")
repo="${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}"
case "$out/" in "$(realpath "${DEV_BULK:?}/builds/hy41")"/*) ;; *) exit 2;; esac
mkdir "$out"
export TMPDIR="$out"
cd "$stage/source"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
python3 -B "$here/cpu_bounded.py" . "$out"
test "$(grep -cF 'slots::expected_taken(c)' "$out/cpu_room.cpp")" = 2
# The generated test driver originally printed only two-slot expected bytes.
# Select the existing CLI's own physical sum, including separately mapped BOs.
sed -i 's/(unsigned long long)slots::expected_taken(c)/(unsigned long long)raw_taken(c)/' "$out/cpu_room.cpp"
grep -qF '(unsigned long long)raw_taken(c)' "$out/cpu_room.cpp"
standin="$repo/draft/work/standin/fake_kfd.cpp"
sha256sum "$standin" "$here"/{cpu_bounded.py,build_striped_room.sh,test_striped_room.py} "$out"/cpu_* > "$out/sources.sha256"
"$repo/heavy.sh" g++ -std=c++20 -O1 -ffunction-sections -fdata-sections -I. -I../build/cmake/generated \
    -Iinclude -I/usr/include/libdrm --param ggc-min-expand=8 --param ggc-min-heapsize=16384 \
    -DHY41_WITH_PROMPT -DVJ_CPU_STANDIN "$out/cpu_room.cpp" "$out/cpu_prompt.cpp" core/gguf_reader.cpp \
    "$standin" -Wl,--gc-sections -lpthread -o "$out/room"
sha256sum --quiet -c "$out/sources.sha256"
sha256sum "$out/room" > "$out/binary.sha256"
"$repo/light.sh" python3 -I -B "$here/test_striped_room.py" "$out" > "$out/room.log"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c "$out/binary.sha256"
grep -E 'CPU rank|BOUNDED_ROOM|^PASS' "$out/room.log"
