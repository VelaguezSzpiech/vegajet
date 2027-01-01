#!/bin/bash
set -euo pipefail
out=$(dirname "$(realpath "$0")")
export TMPDIR="$out"
export W=$(realpath "$out/../..")
export S=$(realpath "$W/../../src")
export T="$S/tools/m5n"
B=$(realpath "$W/../ten100.xSt4H2")
cd "$B"
sed 's#"\$W/budget" \\#"$TMPDIR/budget" \\#' "$W/bbudget" >"$out/budget-build"
grep -q -F -- '-o "$TMPDIR/budget"' "$out/budget-build"
if grep -q -F -- '-o "$W/budget"' "$out/budget-build"; then exit 1;fi
bash "$out/budget-build" >"$out/budget.log" 2>&1
sha256sum "$out/budget"
cmp "$out/budget" "$W/budget"
