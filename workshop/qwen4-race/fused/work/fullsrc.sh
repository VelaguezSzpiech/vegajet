#!/bin/sh
# full.sh N OLD: check build N from src, measure it, compare its kernels with build OLD
cd /srv/dev/projects/qwen4-race/fused; n=$1; old=$2; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL
rm -rf build$n; sh work/check.sh ${SRC:-$PWD/src} $PWD/build$n > work/check$n.txt 2>&1; rc=$?; echo "check exit $rc"; grep -E "FAIL|error|exit" work/check$n.txt | cut -c1-140; [ $rc = 0 ] || exit 1
sh next_block.sh $PWD/build$n pi$n > work/pi$n.txt 2>&1
sh work/tile.sh $PWD/build$n 1:8,8,4 2:8,8,4 4:8,8,4 8:8,8,4 24:8,8,4 > work/tile_$n.txt 2>&1; mkdir -p work/cmp$n; cp work/quick_tile/c*-8,8,4.log work/cmp$n/
../gq3.sh fused-timing-long 90 $PWD/build$n/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats 1 --tokens 97 --baseline $PWD/work/quick_all29/long.ids > work/quick_pi$n/long.log 2>&1; echo "long exit $?"
sh work/suite.sh $PWD/build$n suite$n
grep -E "exit|TEST|DIFF|VERIFY|timed" work/pi$n.txt | cut -c1-110
for f in short long; do awk -v f=$f '/^== chats/{split($5,a,",");m=a[1]} /^decode/{k=f" mtp"m; if(!(k in lo)||$8<lo[k])lo[k]=$8; if($8>hi[k])hi[k]=$8; s[k]+=$8;n[k]++} END{for(k in lo)printf "%s %s-%s mean %.1f (%d)\n",k, lo[k],hi[k],s[k]/n[k],n[k]}' work/quick_pi$n/$f.log | sort; done
grep "^prefill 1127" work/quick_pi$n/long.log | head -3 | cut -c1-60; grep "^STEP" work/quick_pi$n/steps.log | grep -v profiled | sed 's/on the clock.*cards/cards/' | cut -c1-60
for c in 1 2 4 8 24; do [ -f work/cmp$old/c$c-8,8,4.log ] && python3 work/cmp.py work/cmp$old/c$c-8,8,4.log work/cmp$n/c$c-8,8,4.log; done
for b in $old $n; do for x in "prefill:STEP 32 prompt tokens" "raw:STEP one token" "check4:STEP check 4 tokens"; do
awk -v p="${x#*:} (profiled)" '/^STEP/{f=(index($0,p)==1)} f' work/quick_pi$b/steps.log > work/cmp$b/${x%%:*}.log; done; done
for x in prefill raw check4; do python3 work/cmp.py work/cmp$old/$x.log work/cmp$n/$x.log; done
grep -hE "MEASURED.*(chats|prefill)|VERIFY" work/quick_suite$n/*.log | cut -c1-120; date +%T
