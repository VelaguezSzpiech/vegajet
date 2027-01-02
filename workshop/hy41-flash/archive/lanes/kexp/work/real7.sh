#!/bin/bash
set -euo pipefail
B=/srv/dev-bulk/builds/hy41/kexp/emu
for k in ${CASES:-181 180 220 160 231 230 211 210}; do
 echo "== $k"
 (cd ../src; ../../light.sh g++ ${FLAGS:-} -std=c++20 -O1 -w -DHY41_EMU -I. -DTEST_EXP -DVJ_HY_AHEAD=${DEPTH:-1} -DVJ_HY_FMT=${k:0:2} -DVJ_HY_DOWN=${k:2} tests/test_hy41_row1_emu.cpp -o "$B/r$k")
 ../../light.sh nice -n19 ionice -c3 bash -ec 'set -o pipefail; python3 -I real7.py /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001*.gguf "$1" | HY41_EXPERT_STDIN=1 XSCALE=1e-5 "$2"' -- "$k" "$B/r$k"
done
