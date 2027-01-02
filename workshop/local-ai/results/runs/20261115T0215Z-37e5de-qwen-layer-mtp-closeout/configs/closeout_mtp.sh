#!/usr/bin/env bash
set -u
ROOT=$HOME/local-ai
PROJ=$HOME/code/castagna-qwen27b
OUT=$ROOT/run/castagna-qwen27b-59afbb/closeout
mkdir -p $OUT
PROMPT_JSON='{"messages":[{"role":"user","content":"Write a technical paragraph describing how river deltas form, including sediment load, distributary channels, and salt intrusion. Aim for roughly 200 words."}],"max_tokens":256}'
QWEN_SPLIT=layer QWEN_DEVICES=0,1 QWEN_MTP=1 setsid nohup $PROJ/start-native.sh > $OUT/server.log 2>&1 &
srv=$!
for i in $(seq 1 180); do curl -s http://127.0.0.1:8092/health 2>/dev/null | grep -q '"ok"' && break; kill -0 $srv 2>/dev/null || break; sleep 2; done
curl -s http://127.0.0.1:8092/v1/chat/completions -H 'Content-Type: application/json' -d "$PROMPT_JSON" > /dev/null
sleep 1
for rep in 1 2 3 4 5; do
  t0=$(date +%s.%N)
  curl -s http://127.0.0.1:8092/v1/chat/completions -H 'Content-Type: application/json' -d "$PROMPT_JSON" > $OUT/rep$rep.json
  t1=$(date +%s.%N)
  echo "layer-mtp rep$rep wall_s=$(echo "$t1 $t0" | awk '{printf "%.3f", $1-$2}')" | tee -a $OUT/summary.txt
done
grep -E 'draft acceptance|eval time' $OUT/server.log | tail -8 >> $OUT/summary.txt
kill -- -$(ps -o pgid= -p $srv | tr -d ' ') 2>/dev/null
for i in $(seq 1 30); do pgrep -f "llama-server.*8092" >/dev/null || break; sleep 2; done
echo CLOSEOUT_DONE | tee -a $OUT/summary.txt
