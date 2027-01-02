#!/bin/bash
# Mode B smoke: start serve-qwen4-swarm.sh, wait for 3 workers + router, bench B=1,3,6 through the router, record
# per-worker distribution and host RAM, stop cleanly.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-/srv/ai/work/qwen4-bench/swarm-$(date +%Y%m%dT%H%M%S)}; mkdir -p "$OUT"
PORT=${PORT:-8100}
LOGDIR=$OUT bash "$D/serve-qwen4-swarm.sh" > "$OUT/swarm.log" 2>&1 &
sp=$!
ok=0
for _ in $(seq 1 300); do
  sleep 2; kill -0 $sp 2>/dev/null || break
  n=0; for w in 1 2 3; do curl -sf "http://127.0.0.1:$((PORT+w))/health" >/dev/null && n=$((n+1)); done
  [[ $n == 3 ]] && curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { ok=1; break; }
done
if [[ $ok != 1 ]]; then echo "swarm failed to come up"; tail -5 "$OUT"/worker*.log "$OUT/swarm.log"; kill -TERM $sp; wait $sp; exit 1; fi
echo "swarm up ($(date +%T))"; free -g | sed -n 1,2p
for w in 0 1 2; do grep -E 'KV self size|model size|CPU_Mapped|ROCm. model buffer' "$OUT/worker$w.log" | head -3; done
python3 -I "$D/qwen4_bench.py" --port "$PORT" --parallel "${PAR:-1,3,6}" --tokens "${TOK:-256}" 2>&1 | tee "$OUT/bench.txt"
echo "host RAM during swarm:"; free -g | sed -n 2p
for p in $(pgrep -f 'llama-server.*Q4_K_XL'); do echo "worker pid $p RSS $(( $(awk '/VmRSS/{print $2}' /proc/$p/status) / 1024 )) MiB"; done
rocm-smi --showmeminfo vram --csv 2>/dev/null | tail -3
kill -TERM $sp; wait $sp 2>/dev/null
echo "results in $OUT"
