#!/usr/bin/env bash
# Three-way Qwen split comparison (user-specified protocol, 2026-11-15):
# - MTP disabled in all initial arms (QWEN_MTP=0)
# - identical actual prompt depth across arms
# - per-arm: startup/offload logs, prefill t/s, decode t/s, TTFT, peak VRAM
# - warm-up + 5 measured repetitions per arm
# - host-staged allreduce = leading hypothesis, not confirmed cause
set -u
ROOT=$HOME/local-ai
PROJ=$HOME/code/castagna-qwen27b
OUT=$ROOT/run/castagna-qwen27b-59afbb/ab-split
mkdir -p $OUT

PROMPT='Write a technical paragraph describing how river deltas form, including sediment load, distributary channels, and salt intrusion. Aim for roughly 200 words.'
PROMPT_JSON=$(python3 - "$PROMPT" <<'PY'
import json,sys
print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":256}))
PY
)

gen() { # $1 = outprefix; returns wall seconds
  local t0=$(date +%s.%N)
  curl -s http://127.0.0.1:8092/v1/chat/completions -H 'Content-Type: application/json' -d "$PROMPT_JSON" > "$1.json"
  local t1=$(date +%s.%N)
  echo "$t1 $t0" | awk '{printf "%.3f\n", $1-$2}'
}

peak_vram() {
  echo "$(cat /sys/bus/pci/devices/<pci-45>/mem_info_vram_used) $(cat /sys/bus/pci/devices/<pci-48>/mem_info_vram_used)"
}

for arm in "layer:0,1" "tensor:0,1"; do
  split="${arm%%:*}"; devs="${arm##*:}"
  name="sm-$split"
  echo "=== ARM $name (devices $devs, MTP off) ===" | tee -a $OUT/summary.txt
  QWEN_SPLIT=$split QWEN_DEVICES=$devs QWEN_MTP=0 setsid nohup $PROJ/start-native.sh > $OUT/$name-server.log 2>&1 &
  srv=$!
  t_start=$(date +%s.%N)
  ok=0
  for i in $(seq 1 180); do
    curl -s http://127.0.0.1:8092/health 2>/dev/null | grep -q '"ok"' && { ok=1; break; }
    kill -0 $srv 2>/dev/null || break
    sleep 2
  done
  if [[ $ok != 1 ]]; then
    echo "$name: SERVER FAILED TO START" | tee -a $OUT/summary.txt
    kill -- -$(ps -o pgid= -p $srv | tr -d ' ') 2>/dev/null; sleep 3
    continue
  fi
  t_ready=$(date +%s.%N)
  startup=$(echo "$t_ready $t_start" | awk '{printf "%.1f", $1-$2}')
  echo "$name startup_s=$startup" | tee -a $OUT/summary.txt
  # warm-up
  curl -s http://127.0.0.1:8092/v1/chat/completions -H 'Content-Type: application/json' -d "$PROMPT_JSON" > /dev/null
  sleep 1
  # 5 measured reps
  for rep in 1 2 3 4 5; do
    w=$(gen $OUT/$name-rep$rep)
    usage=$(python3 -c "import json;d=json.load(open('$OUT/$name-rep$rep.json'));print(d['usage']['prompt_tokens'],d['usage']['completion_tokens'])")
    echo "$name rep$rep wall_s=$w tokens=$usage vram=$(peak_vram)" | tee -a $OUT/summary.txt
  done
  # TTFT proxy + prefill/decode from server log tail (llama.cpp prints per-request timing)
  grep -E 'prompt eval time|eval time' $OUT/$name-server.log | tail -12 >> $OUT/summary.txt
  # peak VRAM during generation
  echo "$name peak_vram_bytes=$(peak_vram)" | tee -a $OUT/summary.txt
  kill -- -$(ps -o pgid= -p $srv | tr -d ' ') 2>/dev/null
  for i in $(seq 1 30); do pgrep -f "llama-server.*8092" >/dev/null || break; sleep 2; done
  pgrep -f "llama-server.*8092" >/dev/null && { pkill -9 -f "llama-server.*8092"; sleep 2; }
done
echo "AB_SPLIT_DONE" | tee -a $OUT/summary.txt
