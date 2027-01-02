#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only, no native server, sockets, model weights, hardware or queue.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
project=$(realpath "${1:?supply HY41 campaign project root}")
root="${HY41_PROOF_ROOT:-${DEV_BULK:?set DEV_BULK for build artifacts}/builds/hy41}"
out=$(mktemp -d "$root/g-proof.XXXXXXXX")
echo "evidence $out"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out"
cd "$project/spg/src"
sha256sum --quiet -c "$here/source.sha256"
slots="$here/../../slots"
(cd "$here" && sha256sum source.sha256 replay.cpp replay.py prove.sh ../cases.py ../../hy41_text.py \
  ../../chat_template.jinja ../../slots/{capacity,native_state,packed_rows,pages}.hpp > "$out/source.sha256")
df -Pk "$out" > "$out/filesystem.log"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -DHY41_SESSION_CACHE -isystem . -isystem include \
       -isystem /usr/include/libdrm -I"$slots" -fno-sanitize-recover=all -fsanitize=undefined)
g++ --version > "$out/compiler.log"
g++ "${flags[@]}" "$here/replay.cpp" core/hy41_sessions.cpp -lcrypto -o "$out/replay"
python3 -B "$here/replay.py" "$project" "$out/replay" > "$out/observed.csv" 2> "$out/replay.log" || {
    cat "$out/replay.log" >&2
    exit 1
}
(cd "$here" && sha256sum --quiet -c "$out/source.sha256")
sha256sum --quiet -c "$here/source.sha256"
(cd "$out" && sha256sum replay observed.csv replay.log source.sha256 > artifacts.sha256)
cat "$out/replay.log"
