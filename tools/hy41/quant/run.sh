#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Run in the campaign's quant_proof output directory. No model or driver access.
set -euo pipefail
src=$(dirname "$(realpath "$0")")
llama=$(realpath "$1")
installed=$(realpath "$2")
[[ ${PWD##*/} == quant_proof && -f ../packs.json && -d ../native ]]
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
ulimit -v 480000
g=$llama/ggml
cc -std=gnu11 -D_GNU_SOURCE -O1 -ffp-contract=off -ffunction-sections -fdata-sections \
   -I"$g/include" -I"$g/src" -I"$llama/build/ggml/src" "$src/decode.c" \
   "$g/src/ggml-quants.c" "$g/src/ggml.c" -Wl,--gc-sections -lm -o decode
c++ -std=c++17 -O0 -I../native "$src/layout.cpp" -o layout
./layout > layout.txt
python3 -B "$src/proof.py" "$llama" "$installed"
