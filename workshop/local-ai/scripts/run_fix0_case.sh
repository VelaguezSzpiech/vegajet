#!/usr/bin/env bash
# Generic Fix 0 case: switch model, clock trace, two-request client.
# Usage: run_fix0_case.sh <config> <target-tokens> <label> <prompt-file>
set -u
cd $HOME/local-ai
cfg=$1; target=$2; label=$3; pf=$4
./scripts/strata-model.sh "$cfg" || exit 1
file=/tmp/clocks-${label}.csv
./scripts/clock_trace.sh "$file" &
clk=$!
sleep 2
start=$(date +%s)
$HOME/src/strata-0.2.12/.venv/bin/python scripts/fix0_depth_requests.py \
  --model qwen38-coder-iq1m-strata --target-tokens "$target" --label "$label" --prompt-file "$pf"
rc=$?
kill "$clk" 2>/dev/null
echo "rc=$rc elapsed=$(( $(date +%s) - start ))s"
python3 scripts/clock_stats.py "$file"
