#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only. Invoke inside the HY41 project heavy.sh wrapper.
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
source_tree=$(realpath "${1:?G host source directory}")
root="${HY41_PROOF_ROOT:-${DEV_BULK:?set DEV_BULK for build artifacts}/builds/hy41}"
out=$(mktemp -d "$root/q5-proof.XXXXXXXX")
export TMPDIR="$out" PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
echo "evidence $out"
cd "$source_tree"
sha256sum --quiet -c "$here/pinned.sha256"
clang++ -std=c++20 -O2 -Wno-ignored-attributes -Wno-unknown-attributes -Wno-psabi -Wno-pass-failed \
    -I. -DHY41_EMU -Itests/hy41_hip_emu -pthread "$here/selected.cpp" -o "$out/selected"
"$out/selected" > "$out/cpu-only.log"
tail -1 "$out/cpu-only.log"
python3 -B "$here/check.py" "$out/cpu-only.log" > "$out/report.json"
(cd "$out" && sha256sum cpu-only.log report.json selected > artifacts.sha256)
(cd "$here" && sha256sum *.cpp *.py *.sh pinned.sha256 > "$out/source.sha256")
echo "PASS synthetic Q5 ordered lists, bytewise gather, owner-aware state and negative checks"
