#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Create a new, isolated host source tree. Never patch a caller's existing tree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
case ${1:-} in
  D01) patch=D01-copy-index.patch; digest=f437936f458a85d2a969d48c30702f71fad25cae5cba9bee21190707dc79c6e5 ;;
  D02) patch=D02-deep-screen.patch; digest=fa99f65f45c01f41229f38a694c2c47ad62eafe6dcd2c06319007d7d96d87f2c ;;
  *) echo 'usage: apply.sh D01|D02 NEW_DIRECTORY' >&2; exit 2 ;;
esac
archive=$(realpath "${VEGAJET_HY41_PIN:?select thermal90}/source.tgz")
mkdir -- "${2:?new output directory required}"
cd -- "$2"
export TMPDIR=$PWD
cp -- "$archive" source.tgz
cp -- "$here/$patch" candidate.patch
printf '%s  %s\n' 024cdd7cf494505e3a3a7621719b065ce05e6ec3f9580b65ba73ac5cae6e546d source.tgz "$digest" candidate.patch | sha256sum -c -
mkdir src
cd src
tar xzf ../source.tgz
python3 -B "$here/../patch_heat.py"
sha256sum core/{heat_frame,hy41_serve}.hpp tools/hy41_{engine,prompt}.cpp > ../heat.sha256
cp tools/hy41_engine_rows.inc ../heated.inc
# No git worktree discovery, fuzzy anchors or reversed patches.
patch --batch --forward --fuzz=0 -p1 < ../candidate.patch
sha256sum -c ../heat.sha256
cmp core/heat_frame.hpp "$here/../heat_frame.hpp"
if [[ $1 == D01 ]]; then
    awk '/^diff --git a\/tools\/hy41_engine_rows.inc /{emit=1} emit' ../candidate.patch |
        patch --silent --batch --reverse --fuzz=0 -o - tools/hy41_engine_rows.inc > ../restored.inc
    cmp ../heated.inc ../restored.inc
else
    cmp ../heated.inc tools/hy41_engine_rows.inc
fi
sha256sum tools/hy41_engine_rows.inc >> ../heat.sha256
