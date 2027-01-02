#!/bin/bash
# junk/fixed.sh   after all.sh: the same check with its false alarm repaired (1c73f83e), at an ordinary slide (1), then the overall check
cd "$(dirname "$0")/.."; until grep -q DONE junk/all.log; do sleep 5; done
sed -i 's/C=b152617e/C=${JC:-b152617e}/; s/from_b152617e.txt/from_$C.txt/g; s/^set -euo pipefail; /set -euo pipefail; /' junk/build.sh; sed -i 's/SLIDE0=600/SLIDE0=${SL:-600}/' junk/run.sh
JC=1c73f83e junk/build.sh /srv/dev-bulk/builds/hy41/prefill/engine_v21/obj/hy41_prefill_engine.o | tail -1
export PROMPTDIR=$PWD/prompts SL=1; { junk/run.sh fixedshort replay_t 0 "64 ends"; PROMPTS="2040 1 1985 129 64 2 63 33 17 3" junk/run.sh fixedv21 replay_v21 0 "64 read"; PROMPTS="129 3" junk/run.sh fixedplant3 replay_v21 3 "64 read"; } > junk/fixed.log 2>&1
sed -i 's/for x in short v21 v21same8 v21exact; do/for x in short v21 v21same8 v21exact fixedshort fixedv21; do/' check.sh; ./check.sh
