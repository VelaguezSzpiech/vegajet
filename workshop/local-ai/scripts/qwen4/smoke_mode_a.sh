#!/bin/bash
# Mode A smoke: for SPEC in none mtp: start serve-qwen4-tp3.sh, wait for health, bench B=1 and B=4, stop (SIGINT).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-/srv/ai/work/qwen4-bench/$(date +%Y%m%dT%H%M%S)}; mkdir -p "$OUT"
PORT=${PORT:-8091}
for spec in ${SPECS:-none mtp}; do
  echo "=== SPEC=$spec CTX=${CTX:-1048576} ($(date +%T))"
  SPEC=$spec PORT=$PORT bash "$D/serve-qwen4-tp3.sh" > "$OUT/server-$spec.log" 2>&1 &
  pid=$!; ok=0
  for _ in $(seq 1 240); do
    sleep 2; kill -0 $pid 2>/dev/null || break
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { ok=1; break; }
  done
  if [[ $ok != 1 ]]; then echo "server failed to come up; tail:"; tail -25 "$OUT/server-$spec.log"; kill -INT $pid 2>/dev/null; wait $pid; continue; fi
  grep -E 'load time|model size|KV self size|llama_kv|offloaded|mtp|draft|n_ctx' "$OUT/server-$spec.log" | head -12
  python3 -I "$D/qwen4_bench.py" --port "$PORT" --parallel "${PAR:-1,4}" --tokens "${TOK:-256}" 2>&1 | tee "$OUT/bench-$spec.txt"
  rocm-smi --showmeminfo vram --csv 2>/dev/null | tail -3
  kill -INT $pid; for _ in $(seq 1 30); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -TERM $pid 2>/dev/null; wait $pid 2>/dev/null
done
echo "results in $OUT"
