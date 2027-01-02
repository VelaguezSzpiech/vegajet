#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run through the project heavy.sh wrapper.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
host=$(realpath "${1:?isolated G host assembly}")
project=$(realpath "${2:?HY41 project}")
out=$(mktemp -d "$host/bridge.XXXXXXXX")
echo "evidence $out"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out"
cd "$host/source"
sha256sum --quiet -c "$host/staged.sha256"
sed '/^int main() try/,$d' "$here/replay.cpp" > "$out/replay.inc"
g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-sanitize-recover=all -fsanitize=undefined \
 -isystem . -isystem include -isystem /usr/include/libdrm -I"$out" -I"$here/../../slots" \
 "$here/test_bridge.cpp" core/hy41_sessions.cpp -lcrypto -o "$out/check"
cd "$here"
python3 -B - "$project" "$out/check" > "$out/observed.log" <<'PY'
from pathlib import Path
import subprocess,sys
from replay import encode
subprocess.run([sys.argv[2]],input=encode(Path(sys.argv[1])),check=True)
PY
tail -n1 "$out/observed.log"
(cd "$out" && sha256sum check observed.log replay.inc > artifacts.sha256)
