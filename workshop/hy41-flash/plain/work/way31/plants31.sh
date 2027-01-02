#!/bin/bash
# plants31.sh   builds two changed copies (plants and list dump at HEAD; list dump alone at engine_rows2 0184371d), then: every planted mistake must end the dry run with the message of its own check, unplanted copies must pass;
# lists of ways 20 22 26 30 (and exact64) byte for byte those of split10/be2, lists of way 29 (128 rows and tails) those of engine_rows2, 1920 tokens and text ends, three cards
cd "$(dirname "$0")"; B=/srv/dev-bulk/builds/hy41; T=$B/plain/plant31; O=$B/plain/engine_way31; S=$B/plain/way31; R=/srv/dev/projects/hy41-flash; export TMPDIR=$T RS=rs-plants PYTHONDONTWRITEBYTECODE=1; bad=0; H=$(git -C $S rev-parse HEAD)
st=$(python3 -B $R/prefill/work/decode_stamp.py $S)
if [ "$(cat $T/BUILT 2>/dev/null)" != "$H" ]; then rm -rf $T/new $T/r2; for x in new:$H r2:0184371d; do mkdir -p $T/${x%:*}; git -C $S archive ${x#*:} | tar -x -C $T/${x%:*}; done
  python3 plants31.py $T/new/tools/hy41_prefill_engine.cpp && python3 plants31.py $T/r2/tools/hy41_prefill_engine.cpp dump || exit 1
  for M in new r2; do $R/heavy.sh timeout 900 g++ -std=c++20 -O1 -w -I$T/$M -I$O/cmake/generated -I$T/$M/include -I/usr/include/libdrm -DVJ_DECODE_CODE=\"$st\" -c $T/$M/tools/hy41_prefill_engine.cpp -o $T/$M/e.o && $R/light.sh g++ -o $T/$M/engine $T/$M/e.o $(ls $O/obj/*.o | grep -v hy41_prefill_engine) -lpthread -ldl || exit 1; done; echo $H > $T/BUILT; fi
echo "source $H" > plants.log
try() { local way=$1 k=$2 want=$3 o p f r=BAD d; if [ $way = tail ]; then d='64 ends --rows128all'; else d="64 speed --$way"; fi
  o=$(ENDS=193,225 ENDTOK=2 ENG=$T/new/engine VJ_PLANT26=$k DRY="$d" ./engine31.sh dry 2>&1); p=$(grep -m1 ^PLANTED <<< "$o"); f=$(grep -m1 -E "FATAL|^DRY PASS" <<< "$o" | cut -c1-220)
  if [ $k = 0 ]; then grep -q "^DRY PASS" <<< "$o" && r=ok; else [ -n "$p" ] && grep -qE "FATAL.*$want" <<< "$f" && ! grep -q "^DRY PASS" <<< "$o" && r=ok; fi; [ $r = ok ] || bad=$((bad+1)); echo "$r way $way plant $k | $p | $f" >> plants.log; }
while read -r way k want; do try $way $k "$want"; done < plantlist31
echo "PLANTS bad=$bad of $(grep -c . plantlist31)" >> plants.log
D=/tmp/claude-1000/s/575465957431/scratchpad/lists31; rm -rf $D; mkdir -p $D/{be2,new,r2,n29,r2e,n29e}
dump() { VJ_DUMP26=$D/$1 ENG=$2 DRY="$3" ARMTOK=1920 ./engine31.sh dry 2>&1 | grep -E "^DRY PASS|FATAL|^rc" | cut -c1-90 >> plants.log; }
A="64 arms --arm-list exact64,same8small,attend,attsmall,bundle"; dump be2 $B/split10/mut/engine "$A"; dump new $T/new/engine "$A"; A="64 arms --arm-list exact64,rows128"; dump r2 $T/r2/engine "$A"; dump n29 $T/new/engine "$A"
export ENDS=129,193,225,1183,1793 ENDTOK=2; A="64 ends --rows128"; dump r2e $T/r2/engine "$A"; dump n29e $T/new/engine "$A"
eq() { cmp $D/$1/$3 $D/$2/$3 >> plants.log 2>&1 && [ -s $D/$2/$3 ] && echo "LISTS $4 $3 equal, $(stat -c %s $D/$2/$3) bytes $(sha256sum < $D/$2/$3 | cut -c1-16)" >> plants.log || echo "LISTS $4 $3 DIFFER" >> plants.log; }
for w in same8small attend attsmall bundle exact64; do eq be2 new $w "split10/be2"; done; for w in rows128 exact64; do eq r2 n29 $w "engine_rows2"; eq r2e n29e $w "engine_rows2 ends"; done; echo ALLDONE >> plants.log; rm -rf $D
