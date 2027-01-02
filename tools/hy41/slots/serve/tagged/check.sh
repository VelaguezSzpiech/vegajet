#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only transport tests. The underlying descriptor graph is independently
# verified in v1. Only the two pipe headers and tag table may differ here.
set -euo pipefail
umask 077
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd -L)
project=${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}
stage=$1
out=$2
mode=$3
transport=${4:-"$here/../independent.py"}
case "$(realpath "$stage")/" in "$(realpath "$DEV_BULK/builds/hy41")"/*/slots/serve/*/) ;; *) exit 2;; esac
case "$(realpath -m "$out")/" in "$(realpath "$DEV_BULK/builds/hy41")"/*/slots/serve/*/) ;; *) exit 2;; esac
[[ "$out" == /* && "$stage" == /* && ( "$mode" == light || "$mode" == san || "$mode" == opt ) ]]
mkdir "$out" "$out/tagged"
export TMPDIR="$out"
cd "$stage"
sha256sum --quiet -c verified.sha256
sha256sum --quiet -c inputs.sha256
cd source
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../source.sha256
sha256sum --quiet -c ../guard.sha256
python3 -B - <<'PY'
from pathlib import Path
import hashlib
def names(path):
    return dict(line.split('  ',1)[::-1] for line in Path(path).read_text().splitlines())
parent = Path('../parent-source.sha256')
if hashlib.sha256(parent.read_bytes()).hexdigest() != '7ed5e9a17b2284073ff4c4ae7b724344fa35d482fe96402afad78f9e5e49de85':
    raise ValueError('wrong graph source')
old, new = names(parent), names('../source.sha256')
changed = {f for f in old.keys() | new.keys() if old.get(f) != new.get(f)}
if changed != {'./tools/hy41/slots/stream_wire.hpp', './tools/hy41/slots/serve/stream_service.hpp',
               './tools/hy41/slots/serve/stream_tags.hpp'} or not old.keys() <= new.keys():
    raise ValueError(('unexpected changes to v1 proven descriptors', changed))
print('PASS unchanged kernel launch, routing, telemetry, cache, service loop and ownership sources')
PY
cp "$transport" "$out/independent.py"
cp "$here/../test_driver.py" "$out/test_driver.py"
cp "$here/test_tags.py" "$out/tagged/test_tags.py"
export PYTHONPATH="$here/../../../determinism/cancel"
sha256sum "$here"/{check.sh,test_book.cpp,test_tags.py} "$here"/../{test_driver.cpp,test_driver.py} \
    "$out"/{independent.py,test_driver.py,tagged/test_tags.py} "$here"/../../../determinism/cancel/strict.py \
    "$stage/verified.sha256" > "$out/fixtures.sha256"
flags=(-std=c++20 -Wall -Wextra -Werror -pedantic -isystem . -isystem include)
wrapper="$project/light.sh"
opts=(-O0)
if [[ $mode == san ]]; then
    wrapper="$project/heavy.sh"
    opts=(-g1 -O0 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
elif [[ $mode == opt ]]; then
    wrapper="$project/heavy.sh"
    opts=(-O1)
fi
export ASAN_OPTIONS=quarantine_size_mb=16:detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1
"$project/light.sh" clang++ "${flags[@]}" "${opts[@]}" "$here/test_book.cpp" -o "$out/check-book"
"$project/light.sh" "$out/check-book" > "$out/tags.log"
"$wrapper" clang++ "${flags[@]}" "${opts[@]}" -DHY41_SLOT_CPU_FIXTURE "$here/../test_driver.cpp" -pthread -o "$out/check-driver"
"$project/light.sh" timeout --kill-after=10s 180s python3 -B "$out/tagged/test_tags.py" "$out/check-driver" "$out/pipe" > "$out/pipe.log"
grep '^PASS CPU-only full' "$out/tags.log"
grep '^PASS CPU-only private tagged loop' "$out/pipe.log"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
sha256sum --quiet -c "$out/fixtures.sha256"
cd "$out"
sha256sum check-book check-driver *.log fixtures.sha256 pipe/* > evidence.sha256
sha256sum --quiet -c evidence.sha256
sha256sum evidence.sha256
echo 'PASS private C++ tagged transport CPU proofs only.'
