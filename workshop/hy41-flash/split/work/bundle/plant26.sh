#!/bin/bash
# plant26.sh   a copy of the engine with planted mistakes (plant26.py): every one must end the dry run with the message of its own check; without a plant the copy must pass
set -uo pipefail; W=/srv/dev/projects/hy41-flash/split/work/bundle; S=/srv/dev-bulk/builds/hy41/split9/pw; M=/srv/dev-bulk/builds/hy41/split10/mut; O=/srv/dev-bulk/builds/hy41/split10/be; R=/srv/dev/projects/hy41-flash; export TMPDIR=$O PYTHONDONTWRITEBYTECODE=1; mkdir -p $M
if [ "${1:-}" != only ]; then (cd $S; git archive HEAD core tools ops include | tar x -C $M); python3 $W/plant26.py $M/tools/hy41_prefill_engine.cpp || exit 1; I="-I$M -I$O/cmake/generated -I$M/include -I/usr/include/libdrm"
$R/heavy.sh timeout 900 g++ -std=c++20 -O1 -w $I -DVJ_DECODE_CODE=\"$(python3 -B $R/prefill/work/decode_stamp.py $S)\" -c $M/tools/hy41_prefill_engine.cpp -o $M/e.o && $R/light.sh g++ -o $M/engine $M/e.o $(ls $O/obj/*.o | grep -v hy41_prefill_engine) -lpthread -ldl || exit 1; fi
echo "source $(git -C $S rev-parse HEAD)" > $W/plant26.log; bad=0
try() { local way=$1 k=$2 want=$3 o; o=$(ENG=$M/engine VJ_PLANT26=$k DRY="64 speed --$way" $W/engine26.sh dry 2>&1); local f p; p=$(grep -m1 ^PLANTED <<< "$o"); f=$(grep -m1 -E "FATAL|^DRY PASS" <<< "$o" | cut -c1-260)
  if [ $k = 0 ]; then grep -q "^DRY PASS" <<< "$o" && r=ok || r=BAD; else [ -n "$p" ] && grep -qE "FATAL.*$want" <<< "$f" && ! grep -q "^DRY PASS" <<< "$o" && r=ok || r=BAD; fi; [ $r = ok ] || bad=$((bad+1)); echo "$r way $way plant $k | $p | $f" >> $W/plant26.log; }
while read -r way k want; do try $way $k "$want"; done <<'L'
bundle 0
attsmall 0
bundle 1 experts of layer
bundle 2 sites of layer
bundle 3 pieces of layer .*q_b
bundle 4 pieces of layer .*engram kv
bundle 5 pieces of layer .*index k
bundle 6 pieces of layer .*dense gate.up
bundle 7 pieces of layer .*dense down
bundle 8 pieces of layer .*index k
bundle 10 attend of layer
bundle 11 attend of layer
bundle 20 small launches
bundle 21 small launches
bundle 22 small launches
bundle 23 small launches
bundle 30 latents of layer
bundle 31 latents of layer
bundle 32 latents of layer
bundle 33 latents of layer
bundle 34 (latents|attend) of layer
bundle 50 .
bundle 51 .
bundle 52 .
bundle 53 .
bundle 54 .
bundle 55 .
attsmall 1 experts of layer
attsmall 2 sites of layer
attsmall 3 pieces of layer .*q_b
attsmall 10 attend of layer
attsmall 11 attend of layer
attsmall 20 small launches
attsmall 21 small launches
attsmall 22 small launches
attsmall 23 small launches
attsmall 35 latents: .*without it
L
echo "PLANTS bad=$bad" >> $W/plant26.log
