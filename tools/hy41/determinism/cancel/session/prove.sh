#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only proof with G5 source and the patched control-plane path.
set -euo pipefail
umask 077
ulimit -c 0
D=$(realpath "$(dirname "$0")")
H=$(realpath "$1")
R=$(realpath "$2")
LOG=$(realpath "$3")
bulk=$(realpath "$DEV_BULK/builds/hy41")
[[ "$R" == "$bulk"/* && "$H" == "$bulk"/* ]]
W=$(mktemp -d "$R/g-cancel.XXXXXXXX")
echo "$W"
export TMPDIR="$W" LC_ALL=C PYTHONDONTWRITEBYTECODE=1
cd "$H/source"
sha256sum --quiet -c ../staged.sha256
find core tools include ops backends -type f \( -name '*.hpp' -o -name '*.h' -o -name '*.inc' -o -name 'hy41_engine.cpp' -o -name 'hy41_prompt.cpp' -o -name 'hy41_sessions.cpp' \) -print0 | sort -z | xargs -0 sha256sum > "$W/input.sha256"
cat > "$W/pins.sha256" <<PINS
4b6ceb269f179232db7f70dbb2d4fd1de626d4219bbb860240d623d35a49722f  $H/staged.sha256
766805215aedee09e9e0552f602b79d229eb7daf803617e21cc916bca1dfb11b  $W/input.sha256
aad78198d7071ac59f3c4514c47d19729f95fc27027208fb451e46c87c59837a  $H/build/cmake/generated/hsaco_gates.inc
e1be038eb197d657b0fd985e6901b931622d341a3812f8eb1ac14d98a765f2a6  $D/../../compare.py
c63afe8dffea8892b1973c9c2dd868a08ccdc76de68132fd13c96bf4cf6e0bb3  $LOG
PINS
sha256sum "$D"/{test_restore.cpp,test_restore.py,stage.py,prove.sh} "$D"/../{test.cpp,test.py,replay.py,prefill.patch,parser.patch} >> "$W/pins.sha256"
sha256sum --quiet -c "$W/pins.sha256"
mkdir -p "$W/src/build/cmake/generated"
cut -c67- "$W/input.sha256" | xargs -d '\n' cp --parents -t "$W/src"
cp "$H/build/cmake/generated/hsaco_gates.inc" "$W/src/build/cmake/generated/"
cp "$D/../../compare.py" "$W/src/"
cd "$W/src"
sha256sum --quiet -c ../input.sha256
python3 -B "$D/stage.py"
sha256sum tools/hy41_{determinism.hpp,engine_rows.inc} compare.py > ../patched.sha256
if [[ "$#" == 4 && "$4" == prepare ]]; then echo "PASS stage only"; exit 0; fi
flags=(-std=c++20 -O1 -fno-omit-frame-pointer -DHY41_WITH_PROMPT -DHY41_SESSION_CACHE
       -I. -Iinclude -Ibuild/cmake/generated -I/usr/include/libdrm -I..)
g++ "${flags[@]}" "$D/../test.cpp" -o ../native
timeout 15 ../native > ../native.log
PYTHONPATH="$W/src" python3 -B "$D/../test.py" ../native.log "$LOG"
g++ "${flags[@]}" -fsanitize=undefined -fno-sanitize-recover=all "$D/test_restore.cpp" core/hy41_sessions.cpp -lcrypto -o ../restore
timeout 90 ../restore > ../restore.log
PYTHONPATH="$W/src" python3 -B "$D/test_restore.py" ../restore.log
g++ "${flags[@]}" -O0 -c tools/hy41_engine.cpp -o ../engine.o
sha256sum --quiet -c ../patched.sha256
patch -R -p1 --fuzz=0 --batch < ../staged.patch
sha256sum --quiet -c ../input.sha256
cmp compare.py "$D/../../compare.py"
cmp build/cmake/generated/hsaco_gates.inc "$H/build/cmake/generated/hsaco_gates.inc"
sha256sum --quiet -c ../pins.sha256
cd ..
sha256sum native native.log restore restore.log engine.o input.sha256 patched.sha256 pins.sha256 staged.patch > output.sha256
sha256sum --quiet -c output.sha256
echo 'PASS isolated G5 restore, reader, groups, parser, host object, rollback'
