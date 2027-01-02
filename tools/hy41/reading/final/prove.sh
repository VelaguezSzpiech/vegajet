#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run under project heavy.sh, on CPU only. No driver object is linked.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?assembled candidate tree}")
out=$(realpath -m "${2:?fresh bulk output}")
root=$(realpath "${DEV_BULK:?select the build volume}/builds/hy41")
pin=$(realpath "${VEGAJET_HY41_PIN:?select the pinned thermal90 install}")
[[ "$out" == "$root"/* && ! -e "$out" && "$src" == "$root"/* ]]
read -r size model < "$pin/models.size"
[[ "$size" == 72238177280 && $(stat -Lc %s "$model") == "$size" ]]
mkdir -m 700 "$out"
export TMPDIR="$out"
cd "$src/source"
sha256sum --quiet -c "$src/staged.sha256"
sha256sum --quiet -c "$src/inputs.sha256"
cmp tools/hy41_reader_cut.hpp "$here/reader_cut.hpp"
sha256sum --quiet -c <(grep '  tools/hy41_prefill_engine.cpp$' "$here/raw5.sha256")
# The production fatal handler attempts KFD teardown for an open device.
# In this test translation unit an open device is itself a fatal error.
# Keep both KFD and any alternate implementation of KFD out of the link.
mkdir -p "$out/cpu/tools"
python3 -B - "$out/cpu" <<'PY'
from pathlib import Path
import sys
p=Path("tools/hy41_prefill_engine.cpp")
src=p.read_text()
start=src.index("    if (kfd::Device* d = std::exchange(g_dev, nullptr)) {")
end=src.index("    std::exit(asked ? 143 : 1);",start)
if src[start:end].count("\n")!=6 or "d->shutdown()" not in src[start:end]:
    raise SystemExit("unexpected KFD error handler")
(Path(sys.argv[1])/p).write_text(src[:start]+"    if (g_dev) std::abort();\n"+src[end:])
PY
sha256sum "$here"/{prove.sh,prove.cpp} "$src/staged.sha256" "$out/cpu/tools/hy41_prefill_engine.cpp" > "$out/inputs.sha256"
flags=(-std=c++20 -ffunction-sections -fdata-sections -fno-omit-frame-pointer
      -isystem "$out/cpu" -isystem . -isystem "$src/build/cmake/generated" -isystem include -isystem /usr/include/libdrm
      -Wall -Wextra -Werror --param ggc-min-expand=5 --param ggc-min-heapsize=16384)
case "${3:-fast}" in
    fast) flags+=(-O1);;
    san) flags+=(-Og -fno-sanitize-recover=all -fsanitize=address,undefined);;
    *) exit 2;;
esac
g++ "${flags[@]}" "$here/prove.cpp" core/gguf_reader.cpp -Wl,--gc-sections -pthread -o "$out/check"
nm -C "$out/check" > "$out/symbols"
if grep -E 'kfd::Device::' "$out/symbols"; then
   echo "unexpected driver dependency"; exit 1
fi
"$out/check" "$model" >"$out/plans.log"
tail -1 "$out/plans.log"
sha256sum --quiet -c "$src/staged.sha256"
sha256sum --quiet -c "$out/inputs.sha256"
cd "$out"
sha256sum check plans.log inputs.sha256 > output.sha256
