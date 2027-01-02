#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Isolated CPU rebuild. V1 and every shared host and wire remain untouched.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd -L)
parent=$1
out=$2
mode=${3:-host}
project=${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}
case "$(realpath "$parent")/" in "$(realpath "$DEV_BULK/builds/hy41")"/*/slots/serve/*/) ;; *) exit 2;; esac
case "$(realpath -m "$out")/" in "$(realpath "$DEV_BULK/builds/hy41")"/*/slots/serve/*/) ;; *) exit 2;; esac
[[ "$out" == /* && "$parent" == /* && ( "$mode" == source || "$mode" == host ) ]]
mkdir "$out"
export TMPDIR="$out"
cd "$parent"
printf '%s  %s\n' \
  043cc7c51714ae00bfc4b180437619612e0405e03e5cdb520464f1c9ec73893a verified.sha256 \
  c0fedbd610cec7911b6614d45c11256bc160923984c3dbb04fabe91ca95ba30a runtime.sha256 | sha256sum --quiet -c -
sha256sum --quiet -c verified.sha256
sha256sum --quiet -c runtime.sha256
sha256sum --quiet -c inputs.sha256
cd source
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
[[ -z $(find . ! -type f ! -type d -print -quit) ]]
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$out/parent-source.sha256"
cmp ../source.sha256 "$out/parent-source.sha256"
cd "$out"
sha256sum "$here"/{build.sh,compose.py,stream_tags.hpp,../../../compile_host.sh} \
    "$parent"/{guard,inputs,candidate,runtime,verified}.sha256 > inputs.sha256
cp -R "$parent/source" source
cp "$parent"/{guard.sha256,guarded.py} .
python3 -B "$here/compose.py" "$parent" > native.patch
cd source
sha256sum --quiet -c ../parent-source.sha256
patch --batch --forward --fuzz=0 -p1 < ../native.patch
patch --dry-run --batch --reverse --fuzz=0 -p1 < ../native.patch
mkdir -p ../reverse/tools/hy41/slots/serve
files=(tools/hy41/slots/{stream_wire.hpp,serve/stream_service.hpp})
for f in "${files[@]}"; do cp "$f" "../reverse/$f"; done
sed '/^--- \/dev\/null/,$d' ../native.patch | patch -d ../reverse --batch --reverse --fuzz=0 -p1
for f in "${files[@]}"; do cmp "../reverse/$f" "$parent/source/$f"; done
sha256sum --quiet -c ../guard.sha256
sha256sum tools/{hy41_engine.cpp,hy41_engine_rows.inc} core/{hy41_rows_step.hpp,hy41_synth_guard.hpp} \
    tools/hy41/slots/*.{inc,hpp} tools/hy41/slots/serve/* > ../candidate.sha256
find . -type f -print0 | sort -z | xargs -0 sha256sum > ../source.sha256
cd "$out"
sha256sum --quiet -c inputs.sha256
sha256sum parent-source.sha256 guard.sha256 inputs.sha256 native.patch candidate.sha256 source.sha256 > verified.sha256
sha256sum verified.sha256
echo 'PASS tagged wire overlay and reverse proof'
if [[ $mode == source ]]; then exit 0; fi
cd source
"$project/heavy.sh" bash "$here/../../../compile_host.sh" "$out/build"
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../source.sha256
sha256sum --quiet -c ../guard.sha256
cd "$out"
sha256sum --quiet -c verified.sha256
sha256sum --quiet -c inputs.sha256
sha256sum build/hy41_flash > runtime.sha256
tail -n +2 "$parent/runtime.sha256" >> runtime.sha256
sha256sum --quiet -c runtime.sha256
head -1 runtime.sha256
sha256sum runtime.sha256
echo 'PASS tagged CPU-only build. No activation or hardware clearance.'
