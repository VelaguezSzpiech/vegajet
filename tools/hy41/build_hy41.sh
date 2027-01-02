#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
out=$(realpath -m "${1:?usage: build_hy41.sh OUT_DIR}")
pack=$(realpath "${VEGAJET_HY41_PIN:?select the installed thermal90 pack}")
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../..")
[[ "$out" != "$pack" && ! -e "$out/live.sha256" ]] || exit 3
uid=${HY41_WATCH_UID:?pin the workstation-approved watched unique_id}
[[ $uid =~ ^[0-9a-f]{16}$ ]] || exit 3
mkdir -p "$out"
printf '%s\n' "$uid" > "$out/watch.uid"
printf '%s\n' "${HY41_DIAGNOSTIC:-0}" > "$out/diagnostic"
(
    cd "$pack"
    echo 'f8b3fe9d2d4009708160c2f68f821644d76fe0bbe7ed38d3d3e0838234c1a5d4  live.sha256' | sha256sum -c -
    sha256sum -c --quiet live.sha256
)
src=$(mktemp -d "$out/source.XXXXXXXX")
tar xzf "$pack/source.tgz" -C "$src"
cd "$src"
if [[ "${HY41_DIAGNOSTIC:-0}" == 1 ]]; then
    patch -p1 < "$here/determinism/raw.patch"
fi
python3 -B "$here/patch_heat.py"
safe_shutdown=${HY41_SAFE_SHUTDOWN:-0}
[[ "$safe_shutdown" == 0 || "$safe_shutdown" == 1 ]] || exit 3
if [[ "$safe_shutdown" == 1 && "${HY41_HEAT_AUDIT:-0}" != 0 ]]; then
    echo "Safe shutdown candidate is distinct from hash-pinned pulse experiments" >&2
    exit 3
fi
case "${HY41_HEAT_AUDIT:-0}" in
    0) cp "$here/guarded.py" "$out/" ;;
    1) python3 -B "$here/thermal/pulse.py" "$src" "$src/build-guarded.py"
       cp "$src/build-guarded.py" "$out/guarded.py" ;;
    *) echo "Unknown HY41_HEAT_AUDIT" >&2; exit 2 ;;
esac
bash "$here/compile_host.sh" "$src/build"
cp "$src/build/hy41_flash" "$out/"
g++ -std=c++20 -O2 -fPIC -shared -I"$repo/include" "$here/watch.cpp" "$repo/core/spine/thermal_guard.cpp" -o "$out/watch.so"
g++ -std=c++20 -O2 -fPIC -shared -Wl,-z,defs -I"$repo/include" "$here/chat_normalize.cpp" "$repo/core/spine/chat_format.cpp" -o "$out/chat_normalize.so"
cp -r "$pack"/{mod,pmod,arm.txt,k-*.txt,one-base.txt,tokenizer.json,overlay.so,models.size} "$out/"
cp "$here"/{hy41_serve.py,hy41_text.py,hy41_messages.py,chat_template.jinja,resolve.py,test_text.py,page.html} "$out/"
if [[ "$safe_shutdown" == 1 ]]; then
    python3 -B "$here/stage_safe_supervisor.py" "$out"
    cp "$repo/tools/thermal_process.py" "$out/thermal_process.py"
fi
cd "$out"
cmp chat_template.jinja "$pack/chat_template.jinja"
python3 -m py_compile hy41_serve.py hy41_text.py hy41_messages.py guarded.py
sha256sum hy41_flash watch.so watch.uid diagnostic guarded.py resolve.py hy41_serve.py hy41_text.py hy41_messages.py chat_normalize.so test_text.py arm.txt one-base.txt k-*.txt *.jinja tokenizer.json overlay.so page.html models.size mod/* pmod/* >runtime.sha256
if [[ "$safe_shutdown" == 1 ]]; then
    python3 -m py_compile thermal_process.py
    sha256sum thermal_process.py >> runtime.sha256
fi
sha256sum -c --quiet runtime.sha256
