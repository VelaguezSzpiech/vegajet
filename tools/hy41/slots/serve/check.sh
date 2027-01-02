#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only proofs. No model tensors are loaded. The graph test uses GGUF
# header metadata with the existing planning-only allocation callbacks.
set -euo pipefail
umask 077
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd -L)
driver=${3:-"$here/independent.py"}
project=${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}
stage=$1
out=$2
case "$(realpath "$stage")/" in "$(realpath "$DEV_BULK/builds/hy41")"/*/slots/serve/*/) ;; *) exit 2;; esac
case "$(realpath -m "$out")/" in "$(realpath "$DEV_BULK/builds/hy41")"/*/slots/serve/*/) ;; *) exit 2;; esac
[[ "$out" == /* && "$stage" == /* ]]
mkdir "$out"
export TMPDIR="$out"
cd "$stage"
sha256sum --quiet -c verified.sha256
sha256sum --quiet -c inputs.sha256
cd source
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
printf '%s  %s\n' df36e1316183d6ca334f7163c3571948ba034d41ceceb0538f538a4ff1bf9f9b "$driver" | sha256sum --quiet -c -
cp "$driver" "$out/independent.py"
cp "$here/test_driver.py" "$out/test_driver.py"
export PYTHONPATH="$here/../../determinism/cancel"
sha256sum "$here"/{check.sh,test_driver.cpp,test_driver.py,test_graph.cpp.in,test_graph.py} "$out"/{independent.py,test_driver.py} \
    "$here"/../{test_native_batch.cpp,striped-test.patch,sealed-tests.patch} \
    "$here"/../../determinism/cancel/strict.py "$stage/verified.sha256" > "$out/fixtures.sha256"
cp "$here/../test_native_batch.cpp" "$out/"
patch -d "$out" --batch --forward --fuzz=0 -p1 < "$here/../striped-test.patch"
patch -d "$out" --batch --forward --fuzz=0 -p1 < "$here/../sealed-tests.patch"
python3 -B "$here/test_graph.py" "$out/test_native_batch.cpp" > "$out/graph.cpp"
read -r size model < "$VEGAJET_HY41_PIN/models.size"
test "$(stat -c %s -- "$model")" = "$size"
flags=(-std=c++20 -Wall -Wextra -Werror -pedantic -isystem . -isystem include)
export ASAN_OPTIONS=quarantine_size_mb=16:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1
for mode in opt san; do
    opts=(-O1)
    if [[ $mode == san ]]; then
        opts=(-g1 -O0 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    fi
    "$project/heavy.sh" clang++ "${flags[@]}" "${opts[@]}" "$out/graph.cpp" core/gguf_reader.cpp -pthread -o "$out/graph-$mode"
    "$project/heavy.sh" "$out/graph-$mode" "$model" > "$out/graph-$mode.log"
    grep '^PASS CPU-only sealed private host graph proof' "$out/graph-$mode.log"
    "$project/heavy.sh" clang++ "${flags[@]}" "${opts[@]}" -DHY41_SLOT_CPU_FIXTURE "$here/test_driver.cpp" -pthread -o "$out/driver-$mode"
    "$project/light.sh" timeout --kill-after=10s 180s python3 -B "$out/test_driver.py" "$out/driver-$mode" "$out/pipe-$mode" > "$out/pipe-$mode.log"
    grep '^PASS CPU-only private loop' "$out/pipe-$mode.log"
done
cmp "$out/graph-opt.log" "$out/graph-san.log"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
sha256sum --quiet -c "$out/fixtures.sha256"
cd "$out"
sha256sum graph.cpp test_native_batch.cpp graph-{opt,san} driver-{opt,san} *.log fixtures.sha256 pipe-*/* > evidence.sha256
sha256sum --quiet -c evidence.sha256
sha256sum evidence.sha256
echo 'PASS private C++ transport, cache ownership and merged graph CPU proofs only.'
