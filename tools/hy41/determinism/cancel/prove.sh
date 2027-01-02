#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run inside MEM=2500M heavy.sh. Supply the original raw5 source or, with
# HY41_HEAT_AUDIT=1, the independently reproduced raw6g source and staged raw7
# candidate. The original source and the candidate are never written here.
set -euo pipefail
ulimit -c 0
D=$(realpath "$(dirname "$0")")
S=$(realpath "$1"); R=$(realpath "$2"); LOG=$(realpath "$3")
W=$(mktemp -d "$R/proof.XXXXXXXX")
echo "$W"
export TMPDIR="$W" LC_ALL=C
cd "$S"
find core tools include ops backends -type f \( -name '*.hpp' -o -name '*.h' -o -name '*.inc' -o -name 'hy41_engine.cpp' -o -name 'hy41_prompt.cpp' \) -print0 | sort -z | xargs -0 sha256sum > "$W/input.sha256"
check() { printf '%s  %s\n' "$1" "$2" | sha256sum -c -; }
candidate=''
case "${HY41_HEAT_AUDIT:-0}" in
    0) check 31599df3475439a7c7eb03661a789fc732752500cde26512f90449b73cef6da3 "$W/input.sha256" ;;
    1) check 497fa060d0a3a248af116014da6e87972d38b6a8899043196f061757ef10ac94 "$W/input.sha256"
       check 76af233d3572e2ed99360d407fa7a3079a5ab5a5d0e7cd5eb1c1b3531c8daca5 ../runtime.sha256
       candidate=$(realpath "${4:?staged raw7 root}")
       check 5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062 "$candidate/source/core/heat_frame.hpp"
       cmp core/heat_frame.hpp "$candidate/source/core/heat_frame.hpp" ;;
    *) exit 2 ;;
esac
echo 'aad78198d7071ac59f3c4514c47d19729f95fc27027208fb451e46c87c59837a  build/cmake/generated/hsaco_gates.inc' >> "$W/input.sha256"
check e1be038eb197d657b0fd985e6901b931622d341a3812f8eb1ac14d98a765f2a6 "$D/../compare.py"
check c63afe8dffea8892b1973c9c2dd868a08ccdc76de68132fd13c96bf4cf6e0bb3 "$LOG"
sha256sum "$D"/{*.py,*.cpp,*.patch,prove.sh} > "$W/lane.sha256"
mkdir "$W/src"
cut -c67- "$W/input.sha256" | xargs -d '\n' cp --parents -t "$W/src"
cd "$W/src"
sha256sum --quiet -c ../input.sha256
patch -p1 --fuzz=0 --batch --forward < "$D/prefill.patch"
sha256sum tools/hy41_{determinism.hpp,engine_rows.inc} > ../patched.sha256
if [[ -n ${candidate:-} ]]; then
    proof="$W"
    (cd "$candidate/source"
     sha256sum --quiet -c "$proof/patched.sha256"
     sha256sum --quiet -c "$candidate/staged.sha256"
     sha256sum --quiet -c "$candidate/inputs.sha256")
fi
flags=(-std=c++20 -O0 -I. -Iinclude -Ibuild/cmake/generated -I/usr/include/libdrm)
# Exercise the patched branch statements verbatim, not a reconstruction.
python3 -B - <<'PY'
from pathlib import Path
rows = Path('tools/hy41_engine_rows.inc').read_text()
for dest, guard in [('reader.inc','best == UINT32_MAX'), ('groups.inc','pos < cs.tokens.size()')]:
    start = '        if (' + guard + ') {\n'
    assert rows.count(start) == 1
    block = rows[rows.index(start):].split('\n        }\n',1)[0] + '\n        }\n'
    assert block.count('diagnostic::cancel_prefill(') == 1 and 'continue;' in block
    Path('../'+dest).write_text(block)
PY
g++ "${flags[@]}" -I.. -DHY41_WITH_PROMPT "$D/test.cpp" -o ../native
timeout 15 ../native > ../native.log
timeout 15 ../native recompute > ../recompute.log
cp "$D/../compare.py" ../compare.py
patch --batch --fuzz=0 ../compare.py < "$D/parser.patch"
PYTHONPATH="$W" python3 -B "$D/test.py" ../native.log "$LOG"
python3 -B "$D/test_strict.py" ../native.log "$LOG"
python3 -B "$D/test_profile.py" ../native.log ../recompute.log "$LOG"
patch --batch --fuzz=0 -R ../compare.py < "$D/parser.patch"
cmp ../compare.py "$D/../compare.py"
g++ "${flags[@]}" -DHY41_WITH_PROMPT -c tools/hy41_engine.cpp -o ../engine.o
patch -p1 --fuzz=0 --batch -R < "$D/prefill.patch"
sha256sum --quiet -c ../input.sha256
sha256sum --quiet -c ../lane.sha256
cd ..
sha256sum native native.log recompute.log engine.o input.sha256 patched.sha256 lane.sha256 > output.sha256
sha256sum -c output.sha256
echo 'PASS CPU only: native pipe, parser, host object, rollback'
