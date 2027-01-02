#!/bin/bash
# plants21.sh   builds two changed copies (plants and list dump at HEAD; list dump alone at engine_rows2 0184371d), then: every planted mistake must end the dry run with the message of its own check, unplanted copies must pass;
# lists of ways 20 22 26 30 (and exact64) byte for byte those of split10/be2, lists of way 29 (128 rows and tails) those of engine_rows2, 1920 tokens and text ends, three cards
cd "$(dirname "$0")"; B=/srv/dev-bulk/builds/hy41; T=$B/plain/plant21t; O=$B/plain/engine_v21t; S=$B/plain/v21t; R=/srv/dev/projects/hy41-flash; export TMPDIR=$T RS=rs-plants PYTHONDONTWRITEBYTECODE=1; bad=0; H=$(git -C $S rev-parse HEAD)
st=$(python3 -B $R/prefill/work/decode_stamp.py $S)
if [ "$(cat $T/BUILT 2>/dev/null)" != "$H" ]; then rm -rf $T/new $T/r2 $T/w31; for x in new:$H r2:0184371d w31:2cb43c1a; do mkdir -p $T/${x%:*}; git -C $S archive ${x#*:} | tar -x -C $T/${x%:*}; done
  python3 plants21.py $T/new/tools/hy41_prefill_engine.cpp && python3 plants21.py $T/w31/tools/hy41_prefill_engine.cpp && python3 plants21.py $T/r2/tools/hy41_prefill_engine.cpp dump || exit 1
  for M in new r2 w31; do $R/heavy.sh timeout 900 g++ -std=c++20 -O1 -w -I$T/$M -I$O/cmake/generated -I$T/$M/include -I/usr/include/libdrm -DVJ_DECODE_CODE=\"$st\" -c $T/$M/tools/hy41_prefill_engine.cpp -o $T/$M/e.o && $R/light.sh g++ -o $T/$M/engine $T/$M/e.o $(ls $O/obj/*.o | grep -v hy41_prefill_engine) -lpthread -ldl || exit 1; done; echo $H > $T/BUILT; fi
echo "source $H" > plants.log
try() { local way=$1 k=$2 want=$3 o p f r=BAD d; if [ $way = tail ]; then d='64 ends --rows128all'; else d="64 speed --$way"; fi
  o=$(ENDS=193,225 ENDTOK=2 ENG=$T/new/engine VJ_PLANT26=$k DRY="$d" ./engine21.sh dry 2>&1); p=$(grep -m1 ^PLANTED <<< "$o"); f=$(grep -m1 -E "FATAL|^DRY PASS" <<< "$o" | cut -c1-220)
  if [ $k = 0 ]; then grep -q "^DRY PASS" <<< "$o" && r=ok; else [ -n "$p" ] && grep -qE "FATAL.*$want" <<< "$f" && ! grep -q "^DRY PASS" <<< "$o" && r=ok; fi; [ $r = ok ] || bad=$((bad+1)); echo "$r way $way plant $k | $p | $f" >> plants.log; }
while read -r way k want; do try $way $k "$want"; done < plantlist21
# the same mistakes on the way to the cards (replay, no dry run): lists made in advance (line 1148) and, with --no-prefetch, now (line 1834)
g++ $T/new/e.o $O/obj/{gguf_reader,hsaco_gate,hsaco_bundle,vram_planner,grid_planner,gpu_select,host_preflight}.o $O/replay_kfd.o -lpthread -ldl -o $T/new/replay || exit 1
run() { local k=$1 th=$2 want=$3 x=$4 o p f r=BAD; o=$(RP=$T/new/replay PAUSE=0 ARMTOK=1920 ENDS=257 ENDTOK=2 VJ_PLANT26=$k DRY= REPLAYS="64 ends --rows128all$x" ./engine21.sh replay 2>&1); p=$(grep -m1 ^PLANTED <<< "$o"); f=$(grep -m1 FATAL <<< "$o" | cut -c1-200)
  if [ $k = 0 ]; then [ -z "$f" ] && [ "$(grep -c '^END .*equal' <<< "$o")" = 2 ] && r=ok; else grep -q "$th" <<< "$p" && grep -qE "$want" <<< "$f" && ! grep -q '^END ' <<< "$o" && r=ok; fi; [ $r = ok ] || { bad=$((bad+1)); tail -5 <<< "$o" >> plants.out; }; echo "$r run$x plant $k | $p | $f" >> plants.log; }
W='latents of layer .* at position 128: vj_hy41_pre_values_v2, expected'; run 0; run 0 "" "" " --no-prefetch"; run 30 read-ahead "rows128, 128 rows from 128"; run 126 read-ahead "$W"; run 120 read-ahead "latents of layer"; run 126 "main thread" "$W" " --no-prefetch"; run 30 "main thread" "rows128, 128 rows from 128" " --no-prefetch"
echo "PLANTS bad=$bad of $(( $(grep -c . plantlist21) + 7 ))" >> plants.log
D=/tmp/claude-1000/s/575465957431/scratchpad/lists31; rm -rf $D; mkdir -p $D/{be2,new,r2,n29,r2e,n29e,w31,n31,w31e,n31e,w31p,n31p,w31s,n31s,rel,sho}
dump() { local v=TRIAL=; [[ $2 != $T/new/* && $2 != $T/w31/* ]] || v=X=; env $v VJ_DUMP26=$D/$1 ENG=$2 DRY="$3" ARMTOK=1920 ./engine21.sh dry 2>&1 | grep -E "^DRY PASS|FATAL|^rc" | cut -c1-90 >> plants.log; }
A="64 arms --arm-list exact64,same8small,attend,attsmall,bundle"; dump be2 $B/split10/mut/engine "$A"; dump new $T/new/engine "$A"; A="64 arms --arm-list exact64,rows128"; dump r2 $T/r2/engine "$A"; dump n29 $T/new/engine "$A"
export ENDS=129,193,225,1183,1793 ENDTOK=2; A="64 ends --rows128"; dump r2e $T/r2/engine "$A"; dump n29e $T/new/engine "$A"
# against engine_v21 (2cb43c1a): whole text and the ends of the card run
A="64 arms --arm-list exact64,rows128,rows128all"; dump w31 $T/w31/engine "$A"; dump n31 $T/new/engine "$A"; export ENDS=$(cat endslist31) ENDTOK=8; A="64 ends --rows128all --ends-also rows128"; dump w31e $T/w31/engine "$A"; dump n31e $T/new/engine "$A"
eq() { cmp $D/$1/$3 $D/$2/$3 >> plants.log 2>&1 && [ -s $D/$2/$3 ] && echo "LISTS $4 $3 equal, $(stat -c %s $D/$2/$3) bytes $(sha256sum < $D/$2/$3 | cut -c1-16)" >> plants.log || echo "LISTS $4 $3 DIFFER" >> plants.log; }
for w in same8small attend attsmall bundle exact64; do eq be2 new $w "split10/be2"; done; for w in rows128 exact64; do eq r2 n29 $w "engine_rows2"; eq r2e n29e $w "engine_rows2 ends"; done; # the release as it is used, no switch, no --trial: 12 lengths from 1 to 2040 tokens; and the two ways back
export PROMPTS="1 5 63 64 65 127 128 129 200 640 1920 2040"; dump w31p $T/w31/engine "64 read"; dump n31p $T/new/engine "64 read"; for w in same8 exact64; do for x in w31s:w31 n31s:new; do dump ${x%:*} $T/${x#*:}/engine "64 read --$w"; done; done
eq w31p n31p rows128all "engine_v21 default"; eq w31s n31s same8 "engine_v21 way back"; eq w31s n31s exact64 "engine_v21 way back"
for w in rows128all rows128 exact64; do eq w31 n31 $w "engine_v21"; eq w31e n31e $w "engine_v21 ends"; done
# the short texts of the card run launch the same as engine_v21 does for prompts of these lengths
P="$PROMPTS"; export ENDFILE=$R/plain/work/v21/prompts/p2049.i32 PROMPTDIR=$R/plain/work/v21t/prompts PROMPTS="2040 1985 129 64 63 33 17 3 2 1" ENDS=$(cat endslist); dump rel $T/w31/engine "64 read"; dump sho $T/new/engine "64 ends"; eq rel sho rows128all "card run against prompts of engine_v21"
echo ALLDONE >> plants.log; rm -rf $D
