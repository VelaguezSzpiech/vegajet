#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run only after apply.sh. Refuse stale binaries, never run the engine.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
cd "${1:?directory created by apply.sh}"
mkdir proofs
out=$PWD/proofs
export TMPDIR=$out OPENBLAS_NUM_THREADS=1 UBSAN_OPTIONS=halt_on_error=1
unset VJ_HY41_COPY_INDEX VJ_HY41_SCREEN_ROWS VJ_HY41_DIRECT EMU_CLOCK
exec > >(tee "$out/proof.log") 2>&1
cd src
sha256sum -c ../heat.sha256
g++ --version | head -1
clang++ --version | head -1
if cmp -s ../candidate.patch "$here/D01-copy-index.patch"; then
    for t in copy_draft copy_index; do
        g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie -I. "tests/test_hy41_$t.cpp" -o "$out/$t"
        "$out/$t"
    done
    python3 -B "$here/check_copy.py" > "$out/request.cpp"
    g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie -I. "$out/request.cpp" -o "$out/request"
    "$out/request"
    project=${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}
    cp "$project/spf/work/copy_bench.cpp" "$out/"
    cp "$project"/ffn/work/verify/accept-draft_{code,tool}.npz "$out/"
    (cd "$out"; sha256sum -c - <<'HASHES'
ada5580ff1264fdaaa7d2203cd7bae0a0c2a94be4be0d547345fb76c4f804925  copy_bench.cpp
4ea7565bd7b8c29329977ce744beeb785c92e3b01176b7b64ff1460738cc355b  accept-draft_code.npz
09b3bbc4eefcba1357e4ed5d637724ae96f1b127ce24e70c8b7eb0854ecfc141  accept-draft_tool.npz
HASHES
    python3 -B - <<'PY'
import numpy as np
for name, n in [('code', 294), ('tool', 203)]:
    with np.load(f'accept-draft_{name}.npz', allow_pickle=False) as z:
        truth = z['truth'][:, 0]
        if len(truth) != n:
            raise ValueError(name)
        truth.astype('<u4').tofile(name+'.i32')
PY
    )
    g++ -std=c++20 -O1 -I. "$out/copy_bench.cpp" -o "$out/bench"
    for t in code tool; do echo "$t"; "$out/bench" "$out/$t.i32"; done
elif cmp -s ../candidate.patch "$here/D02-deep-screen.patch"; then
    python3 -B "$here/extend_screen.py"
    for t in screen_rows far_refine direct_plan extra_direct_plan extra_far_refine; do
        src=tests/test_hy41_$t.cpp
        if [[ $t == extra_* ]]; then src=../$t.cpp; fi
        clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -Itests/hy41_hip_emu -I. -Iinclude -pthread -Wno-everything "$src" -o "$out/$t"
        if [[ $t == *direct_plan ]]; then
            for screen in unset 0 1 true; do
                unset VJ_HY41_SCREEN_ROWS
                if [[ $screen != unset ]]; then export VJ_HY41_SCREEN_ROWS=$screen; fi
                echo "screen=$screen"
                "$out/$t"
                for width in 2 4; do VJ_HY41_DIRECT=$width "$out/$t"; done
            done
            unset VJ_HY41_SCREEN_ROWS
        else
            "$out/$t"
        fi
    done
else
    echo 'unrecognized candidate' >&2; exit 1
fi
echo 'PASS CPU proofs'
