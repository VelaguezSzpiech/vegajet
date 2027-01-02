#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
stage=$(realpath "$1")
out=$(realpath -m "$2")
root="$DEV_PROJECTS/hy41-flash"
mkdir -- "$out"
export TMPDIR="$out"
cd "$stage/source"
python3 -B "$here/cpu_bounded.py" . "$out"
standin="$root/draft/work/standin/fake_kfd.cpp"
sha256sum "$standin" "$here"/{cpu_bounded.py,build_room.sh} "$out"/cpu_* > "$out/sources.sha256"
"$root/heavy.sh" g++ -std=c++20 -O1 -ffunction-sections -fdata-sections -I. -I../build/cmake/generated \
    -Iinclude -I/usr/include/libdrm --param ggc-min-expand=8 --param ggc-min-heapsize=16384 \
    -DHY41_WITH_PROMPT -DVJ_CPU_STANDIN "$out/cpu_room.cpp" "$out/cpu_prompt.cpp" core/gguf_reader.cpp \
    "$standin" -Wl,--gc-sections -lpthread -o "$out/room"
sha256sum --quiet -c "$out/sources.sha256"
sha256sum "$out/room"
