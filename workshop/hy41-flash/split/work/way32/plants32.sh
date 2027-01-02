#!/bin/bash
# plants32.sh   changed copies of HEAD (plants and list dump) and of ae26812a (list dump). Every planted mistake must end the dry run, or the replay of the run path, with the message of its own check; unplanted copies must pass;
# lists of exact64, 29 and 31 byte for byte those of ae26812a, whole text and text ends, three cards
cd "$(dirname "$0")"; B=/srv/dev-bulk/builds/hy41; T=$B/split10/plant32; O=$B/split10/be32; S=$B/split10/w256; R=/srv/dev/projects/hy41-flash; mkdir -p $T; export TMPDIR=$T RS=rs-plants PYTHONDONTWRITEBYTECODE=1; bad=0; H=$(git -C $S rev-parse HEAD)
st=$(python3 -B $R/prefill/work/decode_stamp.py $S)
if [ "$(cat $T/BUILT 2>/dev/null)" != "$H" ]; then for x in new:$H b31:ae26812a; do rm -rf $T/${x%:*}; mkdir -p $T/${x%:*}; git -C $S archive ${x#*:} | tar -x -C $T/${x%:*}; done
  python3 plants32.py $T/new/tools/hy41_prefill_engine.cpp && python3 plants32.py $T/b31/tools/hy41_prefill_engine.cpp dump || exit 1
  for M in new b31; do $R/heavy.sh timeout 900 g++ -std=c++20 -O1 -w -I$T/$M -I$O/cmake/generated -I$T/$M/include -I/usr/include/libdrm -DVJ_DECODE_CODE=\"$st\" -c $T/$M/tools/hy41_prefill_engine.cpp -o $T/$M/e.o && $R/light.sh g++ -o $T/$M/engine $T/$M/e.o $(ls $O/obj/*.o | grep -v hy41_prefill_engine) -lpthread -ldl || exit 1; done; echo $H > $T/BUILT; fi
echo "source $H" > plants.log; : > plants.out
try() { local way=$1 k=$2 want=$3 o p f r=BAD d; if [ $way = tail ]; then d='64 ends --rows256'; else d="64 speed --$way"; fi
  o=$(ENDS=449,481 ENDTOK=2 ENG=$T/new/engine VJ_PLANT26=$k DRY="$d" ./engine32.sh dry 2>&1); p=$(grep -m1 ^PLANTED <<< "$o"); f=$(grep -m1 -E "FATAL|^DRY PASS" <<< "$o" | cut -c1-220)
  if [ $k = 0 ]; then grep -q "^DRY PASS" <<< "$o" && r=ok; else [ -n "$p" ] && grep -qE "FATAL.*$want" <<< "$f" && ! grep -q "^DRY PASS" <<< "$o" && r=ok; fi; [ $r = ok ] || bad=$((bad+1)); echo "$r way $way plant $k | $p | $f" >> plants.log; }
while read -r way k want; do try $way $k "$want"; done < plantlist32
g++ $T/new/e.o $O/obj/{gguf_reader,hsaco_gate,hsaco_bundle,vram_planner,grid_planner,gpu_select,host_preflight}.o $O/replay_kfd.o -lpthread -ldl -o $T/new/replay || exit 1
run() { local k=$1 th=$2 want=$3 x=$4 o p f r=BAD; o=$(RP=$T/new/replay PAUSE=0 ARMTOK=1920 ENDS=513 ENDTOK=2 VJ_PLANT26=$k DRY= REPLAYS="64 ends --rows256$x" ./engine32.sh replay 2>&1); p=$(grep -m1 ^PLANTED <<< "$o"); f=$(grep -m1 FATAL <<< "$o" | cut -c1-200)
  if [ $k = 0 ]; then [ -z "$f" ] && [ "$(grep -c '^END .*equal' <<< "$o")" = 2 ] && r=ok; else grep -q "$th" <<< "$p" && grep -qE "$want" <<< "$f" && ! grep -q '^END ' <<< "$o" && r=ok; fi; [ $r = ok ] || { bad=$((bad+1)); tail -5 <<< "$o" >> plants.out; }; echo "$r run$x plant $k | $p | $f" >> plants.log; }
W='latents of layer .*, 256 rows from 256, launch from 256: vj_hy41_pre_values_v2'; run 0; run 0 "" "" " --no-prefetch"; run 30 read-ahead "rows128, 256 rows from 256"; run 126 read-ahead "$W"; run 120 read-ahead "latents of layer"; run 126 "main thread" "$W" " --no-prefetch"; run 30 "main thread" "rows128, 256 rows from 256" " --no-prefetch"
echo "PLANTS bad=$bad of $(( $(grep -c . plantlist32) + 7 ))" >> plants.log
D=/tmp/claude-1000/s/575465957431/scratchpad/lists32; rm -rf $D; mkdir -p $D/{b31,new,b31e,newe}
dump() { VJ_DUMP26=$D/$1 ENG=$2 DRY="$3" ARMTOK=1920 ./engine32.sh dry 2>&1 | grep -E "^DRY PASS|FATAL|^rc" | cut -c1-90 >> plants.log; }
A="64 arms --arm-list exact64,rows128,rows128all"; dump b31 $T/b31/engine "$A"; dump new $T/new/engine "$A"; export ENDS=1057,1151,129,159,191,192,193 ENDTOK=8; A="64 ends --rows128all --ends-also rows128"; dump b31e $T/b31/engine "$A"; dump newe $T/new/engine "$A"
eq() { cmp $D/$1/$3 $D/$2/$3 >> plants.log 2>&1 && [ -s $D/$2/$3 ] && echo "LISTS ae26812a $4 $3 equal, $(stat -c %s $D/$2/$3) bytes" >> plants.log || echo "LISTS $4 $3 DIFFER" >> plants.log; }
for w in rows128all rows128 exact64; do eq b31 new $w text; eq b31e newe $w ends; done; echo ALLDONE >> plants.log; rm -rf $D
