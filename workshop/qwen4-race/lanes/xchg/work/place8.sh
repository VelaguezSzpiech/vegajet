#!/bin/bash
# Startup-only version of lanes/ab.sh. Same benchmark source, baseline switches,
# cases and temperatures. Placement cannot be switched in an existing load.
set -euo pipefail
L=xchg; B=/srv/dev/projects/qwen4-race/lanes; D=/srv/dev/projects/qwen4-race/swarm
X=/srv/dev-bulk/builds/qwen4-swarm/lanes/$L; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit; W=$B/$L/work
if [ "${1:-}" != inside ]; then
  gpuq run --exclusive --wait 7200 --max-sec 900 --loads 2 --stop-on-disconnect --purpose qwen4-xchg --desc 'Check if moving the late producer to a wider link makes 30 and 16 chats faster with identical scores; queue placement requires two loads.' -- nice -n 19 taskset -c 6-8 bash "$W/place8.sh" inside
  exit
fi
gpuq verify
# Import only the ab.sh plan and startup settings; no global score writes.
export START='VJ_Q4_HOST_THREADS=2'
A="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=2 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO=$X/k/vj_q4_attn.co
unset VJ_Q4_AR_SPLIT VJ_Q4_AR_INT8 VJ_Q4_AR_STRIPE
for opt in 0 1; do
  echo "Placement arm $opt"
  VJ_Q4_EARLY_X8=$opt "$X/ab_xchg" --kdir "$X/k" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --cache-gb 1 --secs 4 --sustain 60 --slots 30 --max-seq 8192 --ctx "$D/ctx2" --templog "$W/place8-$opt.temps" --plan "$A 30:0 16:0 30:0 16:0 30:0 16:0 30:0 16:0 30:0prof 16:0prof" >"$W/place8-$opt.log" 2>&1
  grep -E '^PLACEMENT|^RESULT|^EXACT|^STEP' "$W/place8-$opt.log"
done
