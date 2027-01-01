#!/bin/bash
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/astra3/work
cd "$W"
B=$W/b/order1
G=(/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf)
mkdir -p "$W/traces"
args=("${G[0]}" "$P/iq1s/work/place/S302.place" "$B/mod" "$P/main/work/t26/in26/fit-code.in" 1200)
cmd=(taskset -c 0-4 env OMP_NUM_THREADS=5 VJ_IQ_LOAD_THREADS=5 VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_ARMS=4 VJ_IQ_CARD_LIMIT_GIB=30.2 VJ_CODE_BOTH=1 VJ_FLOW_KA_VRAM=pool VJ_FLOW_OPT=none VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0
 VJ_IQ_SWEEP_OPTS=0x5f597ffe,0x5f597ffe,0x5f597ffe,0x5f597ffe VJ_IQ_SWEEP_EXPERT_ORDER=1,1,0,0 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_ORDERED_OVERLAP=0
 VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_WARM=1 VJ_IQ_EXACT=1 VJ_IQ_SWEEP_REST_MS=150 VJ_IQ_PAUSE_SEC=45 VJ_IQ_SWEEP_REPS=21
 VJ_STEP_TIMELINE=1 VJ_STEP_TIMELINE_FILE="$W/traces/order1.tsv" "$B/iq" --no-fallback)
VJ_ALLOW_GPU=0 "${cmd[@]}" --dry "${args[@]}" > "$W/order-dry.log" 2>&1
"$B/gate" "$B/mod/"*.hsaco > "$W/order-module-gate.log" 2>&1 || {
 if grep FATAL "$W/order-module-gate.log" | grep -v 'not listed'; then exit 1; fi
}
python3 -I "$P/preflight.py" "${cmd[@]}" --verify-sweep "${args[@]}"
[[ ${1:-} != --cpu ]] || exit 0
python3 -u - <<'WAIT'
import time
from pathlib import Path
start=time.monotonic()
while True:
    kb=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
    if kb>=42*1048576: break
    if time.monotonic()-start>1200: raise SystemExit('RAM wait expired before submission')
    if int(time.monotonic()-start)%60<5: print('Waiting for full-model RAM requirement: available %.1f GiB'%(kb/1048576),flush=True)
    time.sleep(5)
WAIT
VJ_LANE=astra3 VJ_BATCH=0 "$P/card.sh" -c 0,1,2 -t 300 -d "Checks whether expert summation order explains the earlier timing gap, with duplicate controls and the same text and switches" -m "trace: matched historical timing-gap diagnosis with duplicate ordered and unordered arms; existing exact checks stay enforced, no optimization credit" order1 -- "${cmd[@]}" --verify-sweep "${args[@]}"
