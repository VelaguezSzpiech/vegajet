#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only. Never execute a native server or load a checkpoint.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
native=$(realpath "${1:?supply thermal90 source directory}")
project=$(realpath "${2:?supply HY41 campaign project root}")
pack=$(realpath "${3:?supply installed thermal90 pack directory}")
root="${HY41_PROOF_ROOT:-${DEV_BULK:?set DEV_BULK for build artifacts}/builds/hy41}"
out=$(mktemp -d "$root/raw-proof.XXXXXXXX")
echo "evidence $out"
exec > >(tee "$out/results.log") 2>&1
export TMPDIR="$out" PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
cd "$native"
sha256sum --quiet -c "$here/pinned.sha256"
mkdir -p "$out/source/tools"
cp tools/{hy41_prompt.cpp,hy41_prompt.hpp,hy41_engine.cpp,hy41_engine_rows.inc} "$out/source/tools/"
patch --batch --fuzz=0 -p1 -d "$out/source" < "$here/raw.patch"
flags=(-std=c++20 -O2 -I"$out/source" -I. -Itools -Iinclude -I/usr/include/libdrm)
for part in engine prompt; do
    g++ "${flags[@]}" -w -DHY41_WITH_PROMPT=1 -fsyntax-only "$out/source/tools/hy41_$part.cpp"
    echo "PASS: $part syntax"
done
for check in check detail; do
    g++ "${flags[@]}" -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all "$here/$check.cpp" -o "$out/$check"
    "$out/$check" > "$out/$check.log"
    python3 "$here/compare.py" --raw-off "$out/$check.log" "$out/$check.log"
done
# Separate translation units use two different repository host emulators.
# Disable only irrelevant vector ABI and unroll warnings for host compilation.
emu=(-std=c++20 -O2 -Wno-ignored-attributes -Wno-unknown-attributes -Wno-psabi -Wno-pass-failed -I"$out/source" -I.)
clang++ "${emu[@]}" -DHY41_EMU -Itests/hy41_hip_emu -c "$here/packed.cpp" -o "$out/packed.o"
clang++ "${emu[@]}" -Itests/hy41_emu -c "$here/router.cpp" -o "$out/router.o"
clang++ "$out"/{packed,router}.o -pthread -o "$out/counterexample"
"$out/counterexample" | tee "$out/counterexample.log"
python3 "$here/test_compare.py" -v
python3 "$here/test_canary.py" -v
python3 "$here/history.py" "$project/long-context-plan/results" > "$out/history.csv"
python3 "$here/cases.py" "$project" "$pack" > "$out/cases.jsonl"
python3 - "$out" <<'PY'
import csv,json,sys
from pathlib import Path
out=Path(sys.argv[1])
rows=list(csv.DictReader((out/'history.csv').read_text().splitlines()))
assert len(rows) == 13 and all(x['ids_sha_equal']=='True' for x in rows)
assert [x['label'] for x in rows if x['cold_value'] != x['warm_value']] == [
    'boundary-2633-0','boundary-3497-0','A1','B1','A2','Aedit']
assert all((x['cold_value'] == x['warm_value']) == (x['hash_equal']=='True') for x in rows)
cases=[json.loads(line) for line in (out/'cases.jsonl').read_text().splitlines()]
assert len(cases)==402 and len(set(c['process'] for c in cases))==29
print(f'PASS {len(rows)} historical pairs, 6 pre-recompute drifts. {len(cases)} CPU request identities, 0 submitted.')
PY
(cd "$out" && sha256sum history.csv cases.jsonl check.log detail.log counterexample.log counterexample > artifacts.sha256)
(cd "$here" && sha256sum *.cpp *.py *.sh *.patch pinned.sha256 > "$out/source.sha256")
echo "PASS CPU proofs. Hardware parity remains unverified."
