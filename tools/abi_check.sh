#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Device-free gate: nm whitelist first, then optional libabigail layout check.
set -euo pipefail
export LC_ALL=C
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# -ge 1 && $# -le 2 ]] || { echo "usage: $0 library.so [baseline.abixml]" >&2; exit 2; }
LIB=$1
BASELINE=${2:-$ROOT/abi/vegajet_kfd.abixml}
[[ -f $LIB ]] || { echo "missing library: $LIB" >&2; exit 2; }
WORK=$(mktemp -d "${TMPDIR:-/tmp}/vj-kfd-abi.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
# Preserve symbol versions and include ALL exports, not just vj_kfd_*.
nm -D --defined-only --format=posix "$LIB" > "$WORK/nm"
awk '{print $1}' "$WORK/nm" | sort > "$WORK/symbols"
diff -u "$ROOT/abi/vegajet_kfd.symbols" "$WORK/symbols"
echo "PASS nm exported symbols match VEGAJET_KFD_1"
cat "$WORK/symbols"
if command -v abidw >/dev/null 2>&1 && command -v abidiff >/dev/null 2>&1; then
    [[ -s $BASELINE ]] || { echo "missing libabigail baseline: $BASELINE" >&2; exit 1; }
    abidw --exported-interfaces-only --no-show-locs --no-corpus-path --no-comp-dir-path --no-elf-needed \
        --header-file "$ROOT/include/vegajet/kfd.h" --drop-private-types \
        --out-file "$WORK/current.abixml" "$LIB"
    # The stub deliberately has a different SONAME; only the real library installs.
    abidiff --ignore-soname --no-default-suppression "$BASELINE" "$WORK/current.abixml"
    echo "PASS abidw/abidiff ABI baseline"
else
    echo "SKIP abidw/abidiff: install abigail-tools for the type/layout gate"
fi
