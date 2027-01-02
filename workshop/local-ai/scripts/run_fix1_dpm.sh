#!/usr/bin/env bash
# Fix 1: DPM high A/B at 262K. Writes `high`, always restores `auto` via trap.
set -u
cd $HOME/local-ai
LEVEL=/sys/class/drm/card0/device/power_dpm_force_performance_level
restore() { echo auto | sudo -n tee "$LEVEL" >/dev/null; echo "restored: $(cat "$LEVEL")"; }
trap restore EXIT INT TERM
echo high | sudo -n tee "$LEVEL" >/dev/null
echo "dpm: $(cat "$LEVEL")"
./scripts/strata-model.sh coder-262k || exit 1
./scripts/clock_trace.sh /tmp/clocks-262k-dpmhigh.csv & clk=$!
sleep 2
start=$(date +%s)
$HOME/src/strata-0.2.12/.venv/bin/python - <<'PY'
import sys
sys.argv=['x','--model','qwen38-coder-iq1m-strata','--target-tokens','261000','--label','262k-dpmhigh','--prompt-file','results/corpus-unique.txt']
exec(open('$HOME/local-ai/scripts/fix0_depth_requests.py').read())
PY
rc=$?
kill "$clk" 2>/dev/null
echo "rc=$rc elapsed=$(( $(date +%s) - start ))s"
./scripts/strata-model.sh stop
