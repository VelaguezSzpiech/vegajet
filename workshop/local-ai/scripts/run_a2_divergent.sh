#!/usr/bin/env bash
# Triage action 2: divergent-history gate for draft-mtp. Sequential arms on the same GPU.
# Requires: guard running, cap 200 W, port 18110/18111/18112 free, no other GPU load.
set -u
cd $HOME/local-ai
IMAGE=sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c
COMMON=(--rm --network host --user 1000:1000 --group-add 992 --group-add 44
  --device=/dev/kfd --device=/dev/dri
  -v $HOME/src/llama.cpp/build/bin:/bin-llama:ro -v $MNT/d/LocalAI/models:/models:ro
  --device=/dev/nvidia0 --device=/dev/nvidiactl --device=/dev/nvidia-uvm
  -v /usr/local/cuda:/usr/local/cuda:ro
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09:/driver/libcuda.so.1:ro
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.615.71.09:/driver/libnvidia-ptxjitcompiler.so.1:ro
  -e LD_LIBRARY_PATH=/bin-llama:/opt/rocm-6.4.4/lib:/usr/local/cuda/targets/x86_64-linux/lib:/driver
  --entrypoint /bin-llama/llama-server "$IMAGE")
FLAGS=(-m $AI_MODELS/flash-next/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf -dev ROCm0,CUDA0 -ngl 99
  -ncmoe 5 -lm mmap -lzm on -fa on -t 16 -b 2048 -ub 1024 -sm layer -ts 42,6 -tb 16 -c 12288 -np 1
  --fit off --jinja --host 127.0.0.1 --moe-cache-mib 0 -lv 5 --cache-ram 12288 --ctx-checkpoints 8)
MTP=(--spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1
  -devd ROCm0 --spec-draft-n-max 3)

start_arm() { # $1=port $2=name $3=logfile ; rest via ARMF montage
  local port=$1 name=$2 log=$3; shift 3
  sudo -n docker run "${COMMON[@]}" --name "$name" "${FLAGS[@]}" --port "$port" "$@" >"$log" 2>&1 &
  for _ in $(seq 1 180); do
    if curl -sf "127.0.0.1:$port/health" >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  echo "SERVER FAILED to become healthy on $port (log: $log)"; tail -20 "$log"; return 1
}
stop_arm() { sudo -n docker kill "$1" >/dev/null 2>&1; sleep 20; }

echo "== ARM mtp =="
start_arm 18111 mi50-divergent-mtp /tmp/divergent-mtp.log "${MTP[@]}" || exit 1
python3 scripts/divergent_test.py mtp --port 18111; rc_mtp=$?
stop_arm mi50-divergent-mtp 2>/dev/null
grep -E "f_keep|checkpoint|forcing full prompt" /tmp/divergent-mtp.log | tail -5

echo "== ARM nodraft =="
start_arm 18112 mi50-divergent-nodraft /tmp/divergent-nodraft.log || exit 1
python3 scripts/divergent_test.py nodraft --port 18112; rc_nd=$?
stop_arm mi50-divergent-nodraft 2>/dev/null
grep -E "f_keep|checkpoint|forcing full prompt" /tmp/divergent-nodraft.log | tail -5

echo "mtp rc=$rc_mtp nodraft rc=$rc_nd"
[ "$rc_mtp" -eq 0 ] && [ "$rc_nd" -eq 0 ]
