#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Relink a verified pair or striped engine with the matching reviewed publisher.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -L)
host="$here/.."
project=/srv/dev/projects/hy41-flash
base=$(realpath "$1")
out=$(realpath -m "$2")
case "$out/" in "$(realpath /srv/dev-bulk/builds/hy41)"/*) ;; *) exit 2;; esac
case "$(basename "$base")" in
  raw-v2)
    runtime=577747cabbe78f2895af0af44ab869727108a532acb183cb8063d11c62534739
    candidate=f6cc2a77800e169afc311b556bd7a75c73bd4c30705684c16e9c402f67425011
    inputs=34a6d814e4700a5bf0ab8f47975d9412ec5a3a5bcd6480f4d882175f07dfdcb7 ;;
  stripes-v4)
    runtime=0f90e676d7036fbc58c0832407e8ea34a9636f18f389d3d9ff36655c8c5aa34b
    candidate=1b8ae95106dbf2d2526506e9f275e34e3332338205998f908f67253cda039d10
    inputs=081ed1e750d7774174d326d9af1a96367c13fc2efc2d33356786601f17db814a ;;
  *) exit 3 ;;
esac
cd "$base"
printf '%s  %s\n' "$runtime" runtime.sha256 "$candidate" candidate.sha256 "$inputs" inputs.sha256 \
  d5a7b78138a482813f987ed37c8ad6f630e8bf35744d0a9dca0f76644e799d99 guard.sha256 | sha256sum --quiet -c -
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c runtime.sha256
(cd source; sha256sum --quiet -c ../candidate.sha256; sha256sum --quiet -c ../guard.sha256)
mkdir "$out"
export TMPDIR="$out"
cd "$out"
sha256sum "$here"/build_monitored.sh "$host"/{compile_host.sh,thermal/pulse.py,thermal/dispatch.hpp,guarded.py} \
    "$base"/{runtime,inputs,candidate,guard}.sha256 > inputs.sha256
cp -R "$base/source" source
cp "$base/candidate.sha256" .
cd source
python3 -B "$host/thermal/pulse.py" "$PWD" ../guarded.py
printf '%s  %s\n' 5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062 core/heat_frame.hpp \
    cd433de4debedffadca5293673b1b2bc9bb0a147b315c630d56378ad7a223798 ../guarded.py > ../guard.sha256
tail -n +2 "$base/guard.sha256" >> ../guard.sha256
# Every other source file must be byte-identical to the reviewed variant.
diff -qr --exclude=heat_frame.hpp "$base/source" .
test "$(find . -name heat_frame.hpp)" = ./core/heat_frame.hpp
sha256sum --quiet -c ../guard.sha256
sha256sum --quiet -c ../candidate.sha256
"$project/heavy.sh" bash "$host/compile_host.sh" "$out/build"
sha256sum --quiet -c ../guard.sha256
sha256sum --quiet -c ../candidate.sha256
cd "$out"
sha256sum --quiet -c inputs.sha256
sha256sum build/hy41_flash > runtime.sha256
tail -n +2 "$base/runtime.sha256" >> runtime.sha256
sha256sum --quiet -c runtime.sha256
head -1 runtime.sha256
sha256sum runtime.sha256
echo "PASS $runtime plus thermal-v3 pair. CPU build only."
