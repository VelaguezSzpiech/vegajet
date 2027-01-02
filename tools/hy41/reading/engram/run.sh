#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Invoke under the campaign heavy.sh from a fresh bulk output directory.
set -euo pipefail
umask 077
ulimit -c 0
export TMPDIR=$PWD
unset PYTHONOPTIMIZE
here=$(realpath "$(dirname "$0")")
tools=$(realpath "$here/../..")
base=$(realpath "${1:?campaign build root}")
[[ ! -e source && $PWD == "$base"/engram/* ]]
exec > >(tee run.log) 2>&1
cp -a "$base/native" source
(
    cd source
    sha256sum --quiet -c "$tools/determinism/pinned.sha256"
    patch --batch --fuzz=0 -p1 < "$tools/determinism/raw.patch"
    python3 -B "$tools/patch_heat.py"
    for variant in before default zero; do
        opt=()
        if [[ $variant == default ]]; then patch --batch --fuzz=0 -p1 < "$here/r01.patch"; fi
        if [[ $variant == zero ]]; then opt=(-DVJ_HY41_R01=0); fi
        echo '#include "core/hy41_uring.hpp"' | g++ -std=c++20 -I. "${opt[@]}" -E -P -x c++ - | sha256sum > "../$variant.sha256"
        cmp ../before.sha256 "../$variant.sha256"
    done
    echo 'PASS default and explicit zero preprocessed identical'
)
bash "$here/build.sh"
sha256sum "$here"/*.{cpp,py,sh,patch} "$tools"/{patch_heat.py,heat_frame.hpp,determinism/raw.patch} "$base/assets.json" source/core/hy41_{uring,rows,step,table_ram,table_copy}.hpp source/tools/hy41_{engine.cpp,engine_rows.inc,prompt.cpp,live/tokenizer.json} *.inc ids.txt A B > inputs.sha256
python3 -B "$here/blocks.py" "$base/assets.json" | tee blocks.log
(
    cd source
    patch --batch --fuzz=0 -R -p1 < "$here/r01.patch"
    cmp core/hy41_uring.hpp "$base/native/core/hy41_uring.hpp"
    echo 'PASS exact reversal'
    patch --batch --fuzz=0 -p1 < "$here/r01.patch"
)
sha256sum -c --quiet inputs.sha256
sha256sum [0-4]-*.log blocks.log > evidence.sha256
