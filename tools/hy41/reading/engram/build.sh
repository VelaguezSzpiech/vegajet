#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
here=$(realpath "$(dirname "$0")")
export TMPDIR=$PWD
python3 -B "$here/prepare.py"
flags=(-std=c++20 -Isource -Isource/tools -Isource/include -I/usr/include/libdrm -pthread -DHY41_WITH_PROMPT=1)
for mode in A B; do
    opt=()
    if [[ $mode == B ]]; then opt=(-DVJ_HY41_R01=1); fi
    g++ "${flags[@]}" "${opt[@]}" -w -fsyntax-only source/tools/hy41_engine.cpp
    echo "PASS engine syntax $mode"
    g++ "${flags[@]}" "${opt[@]}" -O1 -g0 -w -I. -fno-access-control -ffunction-sections -fdata-sections -Wl,--gc-sections "$here/proof.cpp" source/core/gguf_reader.cpp -o "$mode"
    echo "PASS prompt + CPU reader build $mode"
done
g++ "${flags[@]}" -O2 source/tests/test_hy41_row_decode.cpp -o row_decode
./row_decode
g++ -std=c++20 -I"$here/../../../.." -pthread -O2 -Wall -Wextra -Werror -pedantic -ffp-contract=off "$here/../test_reading.cpp" -o reading
./reading
