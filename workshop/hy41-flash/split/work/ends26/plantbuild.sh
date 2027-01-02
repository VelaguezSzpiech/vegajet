#!/bin/bash
# plantbuild.sh   both changed copies (plants and list dump at HEAD, list dump alone at 523d4287, the source of split10/be)
set -euo pipefail; B=/srv/dev-bulk/builds/hy41/split10; O=$B/be2; R=/srv/dev/projects/hy41-flash; export TMPDIR=$B PYTHONDONTWRITEBYTECODE=1; st=$(python3 -B $R/prefill/work/decode_stamp.py /srv/dev-bulk/builds/hy41/split9/pw)
for M in $B/mut $B/mutold; do rm -f $M/engine; $R/heavy.sh timeout 900 g++ -std=c++20 -O1 -w -I$M -I$O/cmake/generated -I$M/include -I/usr/include/libdrm -DVJ_DECODE_CODE=\"$st\" -c $M/tools/hy41_prefill_engine.cpp -o $M/e.o; $R/light.sh g++ -o $M/engine $M/e.o $(ls $B/be/obj/*.o | grep -v hy41_prefill_engine) -lpthread -ldl; done; echo BUILT
