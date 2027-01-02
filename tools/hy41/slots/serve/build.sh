#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# CPU-only. Build and verify an opt-in private host. No launcher or activation.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd -L)
parent=$1
out=$2
mode=${3:-host}
project=${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}
case "$(realpath "$parent")/" in "$(realpath "$DEV_BULK/builds/hy41")"/*/slots/stripes-v4-p1/) ;; *) exit 2;; esac
case "$(realpath -m "$out")/" in "$(realpath "$DEV_BULK/builds/hy41")"/*/slots/serve/*/) ;; *) exit 2;; esac
[[ "$out" == /* && "$parent" == /* && ( "$mode" == source || "$mode" == host ) ]]
mkdir "$out"
export TMPDIR="$out"
cd "$parent"
printf '%s  %s\n' \
  6b41940fbcfaf8751dcce31854aadf7c0dc0816494014012c3127aee3b698b94 guard.sha256 \
  978295b2e653924b795203e8bf6b2822f3a010dce402ad5ef882ad361024cb5f inputs.sha256 \
  1b8ae95106dbf2d2526506e9f275e34e3332338205998f908f67253cda039d10 candidate.sha256 \
  2a4870beef494bd9753ac0fe34ec1e8d2e4106f5f41e6120b40c12226a8b4de5 runtime.sha256 | sha256sum --quiet -c -
sha256sum --quiet -c runtime.sha256
sha256sum --quiet -c inputs.sha256
cd source
sha256sum --quiet -c ../candidate.sha256
sha256sum --quiet -c ../guard.sha256
[[ -z $(find . ! -type f ! -type d -print -quit) ]]
find . -type f -print0 | sort -z | xargs -0 sha256sum > "$out/parent-source.sha256"
printf '%s  %s\n' ac6170ec79e79ce71708989e1b5673ed61e78dd45a1f8f677febae62b242777e "$out/parent-source.sha256" | sha256sum --quiet -c -
cd "$out"
sha256sum "$here"/{build.sh,patch.py,stream_service.hpp,stream_cache.hpp,native_serve.inc} \
    "$here"/../{stream.hpp,stream_wire.hpp,stream_state.hpp,../compile_host.sh} \
    "$parent"/{guard,inputs,candidate,runtime}.sha256 > inputs.sha256
cp -R "$parent/source" source
cp "$parent"/{guard.sha256,guarded.py} .
python3 -B "$here/patch.py" "$parent" > native.patch
cd source
sha256sum --quiet -c ../parent-source.sha256
patch --batch --forward --fuzz=0 -p1 < ../native.patch
patch --dry-run --batch --reverse --fuzz=0 -p1 < ../native.patch
mkdir -p ../reverse/{tools/hy41/slots,core}
files=(tools/hy41_engine.cpp tools/hy41_engine_rows.inc tools/hy41/slots/{bounded.hpp,native_batch.hpp} core/hy41_synth_guard.hpp)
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
echo 'PASS private patch and stock reverse, all source and guard files accounted for'
if [[ $mode == source ]]; then exit 0; fi
cd source
"$project/heavy.sh" bash "$here/../../compile_host.sh" "$out/build"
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
echo 'PASS CPU-only build. No package activation or hardware clearance.'
