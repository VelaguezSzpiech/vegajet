#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only graph and trace proofs. Never execute the compiled inference binary.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -L)
pack=$(realpath "${VEGAJET_HY41_PIN:?select the installed pinned pack}")
project=$(realpath "${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}")
build=$(realpath "${1:?select a successful build_sealed.sh output}")
out=$(realpath -m "${2:?supply a fresh output directory}")
case "$out/" in "$(realpath "${DEV_BULK:?}/builds/hy41")"/*) ;; *) exit 2;; esac
mkdir -- "$out"
export TMPDIR="$out" PYTHONDONTWRITEBYTECODE=1
cd "$build"
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c runtime.sha256
cd source
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
if [[ -f ../guarded.py ]]; then
    printf '%s  %s\n' 5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062 core/heat_frame.hpp \
        cd433de4debedffadca5293673b1b2bc9bb0a147b315c630d56378ad7a223798 ../guarded.py | sha256sum --quiet -c -
else
    cmp core/heat_frame.hpp "$here/../heat_frame.hpp"
fi
sha256sum "$here"/{test_native_batch.cpp,striped-test.patch,sealed-tests.patch,private_turns.py,compare_slots.py,test_compare_slots.py,verify_sealed.sh} \
    "$here"/../determinism/{cases.py,compare.py,test_compare.py} "$project/spg/src/tests/hy41_sprint/session_client.py" \
    "$project/spg/src/AGENTS.md" > "$out/fixtures.sha256"
python3 -B "$here/test_compare_slots.py" -v
read -r size model < "$pack/models.size"
test "$(stat -c %s -- "$model")" = "$size"
cp "$here/test_native_batch.cpp" "$out/"
patch -d "$out" --batch --forward --fuzz=0 -p1 < "$here/striped-test.patch"
patch -d "$out" --batch --forward --fuzz=0 -p1 < "$here/sealed-tests.patch"
ulimit -c 0
flags=(-std=c++20 -Wall -Wextra -Werror -isystem . -isystem include --param ggc-min-expand=8 --param ggc-min-heapsize=16384)
for mode in opt san; do
    extra=(-O1)
    if [[ $mode == san ]]; then
        extra=(-g1 -O0 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    fi
    "$project/heavy.sh" g++ "${flags[@]}" "${extra[@]}" "$out/test_native_batch.cpp" core/gguf_reader.cpp \
        -pthread -o "$out/check-$mode"
    export ASAN_OPTIONS=quarantine_size_mb=16:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1
    python3 -B "$here/private_turns.py" "$project" "$pack" 2> "$out/turns-$mode.log" |
        "$project/heavy.sh" "$out/check-$mode" "$model" --turns > "$out/$mode.log"
    grep -q '^PASS rejected private endpoint mutations=' "$out/$mode.log"
    grep -q '^PASS M03 actual graphs=' "$out/$mode.log"
    grep '^PASS ' "$out/$mode.log"
done
cmp "$out/turns-opt.log" "$out/turns-san.log"
cmp "$out/opt.log" "$out/san.log"
sha256sum --quiet -c "$out/fixtures.sha256"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
cd "$build"
sha256sum --quiet -c runtime.sha256
cd "$out"
export LC_ALL=C
awk '/^KERNEL / {print $2}' opt.log | sort -u > required.list
readelf --wide --dyn-syms "$pack"/mod/*.hsaco | awk '$4=="FUNC" && $8~/^vj_hy41_/ {print $8}' \
    | sort -u > symbols.list
test -s required.list
comm -23 required.list symbols.list > absent.list
test ! -s absent.list
wc -l required.list symbols.list absent.list
sha256sum test_native_batch.cpp opt.log san.log turns-*.log check-* *.list "$build/runtime.sha256" > proofs.sha256
sha256sum -c proofs.sha256
echo 'PASS CPU checks. Device execution and numerical parity remain unverified.'
