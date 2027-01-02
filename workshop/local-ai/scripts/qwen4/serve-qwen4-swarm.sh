#!/bin/bash
# Mode B — 3 independent single-card Qwen4-35B-A3B UD-Q4_K_XL workers (one per MI50, no cross-card traffic) behind
# swarm_router.py (prefix affinity). The PLE/n-gram table is mmap'd read-only from one file, so the page cache holds
# it once for all 3 workers. Run inside a whole-rig gpuq window. Env: PORT (router) CTX NP SPEC(mtp|none) HOST.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
LLAMA=${LLAMA:-$HOME/src/llama.cpp-qwen4/build/bin/llama-server}
M=${M:-/srv/ai/models/qwen/qwen4-35b-a3b/unsloth/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
PORT=${PORT:-8100} HOST=${HOST:-127.0.0.1} CTX=${CTX:-262144} NP=${NP:-2} SPEC=${SPEC:-mtp} DRAFT_N=${DRAFT_N:-2}
LOGDIR=${LOGDIR:-/srv/ai/work/qwen4-swarm}; mkdir -p "$LOGDIR"
unset HIP_VISIBLE_DEVICES
export ROCBLAS_TENSILE_LIBPATH=${ROCBLAS_TENSILE_LIBPATH:-/srv/dev/opt/rocblas-gfx906-tensile-6.3}
UB=${UB:-$([[ $CTX -gt 262144 ]] && echo 128 || echo 512)}
pids=()
cleanup() { for p in "${pids[@]}"; do kill -INT "$p" 2>/dev/null; done; sleep 15; for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null; done; }
trap cleanup INT TERM EXIT
for i in 0 1 2; do
  wport=$((PORT + 1 + i))
  args=(-m "$M" --host 127.0.0.1 --port "$wport" -ngl 999 -dev "ROCm$i" -c "$CTX" -np "$NP" --kv-unified -cb
        -fa on -ctk q8_0 -ctv q8_0 -ub "$UB" -b 512 --lazy-mode auto --jinja --metrics --cache-reuse 256 -a qwen4-35b-a3b)
  [[ $SPEC == mtp ]] && args+=(--spec-type draft-mtp --spec-draft-n-max "$DRAFT_N")
  "$LLAMA" "${args[@]}" > "$LOGDIR/worker$i.log" 2>&1 &
  pids+=($!)
done
python3 -I "$D/swarm_router.py" --host "$HOST" --port "$PORT" --workers "$((PORT+1)),$((PORT+2)),$((PORT+3))" > "$LOGDIR/router.log" 2>&1 &
pids+=($!)
echo "swarm: workers ${PORT}+1..3, router :$PORT, logs $LOGDIR"
wait -n "${pids[@]}"; echo "a swarm process exited; stopping all"
