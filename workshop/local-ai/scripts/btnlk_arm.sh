#!/usr/bin/env bash
# Bottleneck-table (d476e7) one-arm runner for Strata serve measurements.
# Usage: btnlk_arm.sh <arm-label> <config.json> <target-tokens> <baseline-id|-> <drop-cache:0|1> <purpose>
# Records the arm with scripts/bench_record.py (start/finish), drives two request pairs through
# scripts/fix0_depth_requests.py, and prints the engine's per-request lines for the result step.
set -u
ROOT=$HOME/local-ai
VENV=$HOME/src/strata-0.2.12/.venv/bin/python
label=$1; cfg=$2; depth=$3; baseline=$4; drop=$5; purpose=$6
RID="$(date -u +%Y%m%dT%H%MZ)-d476e7-${label}"
cfg=$(readlink -f "$cfg")
model_name=$(python3 -c "import json,sys;print(json.load(open('$cfg'))['model_name'])")
native=$(python3 -c "import json;d=json.load(open('$cfg'))['args'];print(d[d.index('--native')+1])")
ple=$(python3 -c "import json;d=json.load(open('$cfg'))['args'];print(d[d.index('--ple-gguf')+1])")
flags=$(python3 -c "
import json;d=json.load(open('$cfg'))['args']
keep=('--max-context','--kv','--kv-resident','--spec','--ple-io','--ple-row-cache')
print(' '.join(a+' '+b for a,b in zip(d,d[1:]) if a in keep))")

cd "$ROOT" || exit 1
set -- --id "$RID" --session d476e7 --kind benchmark --purpose "$purpose" \
  --model "$native" --model "$ple" \
  --engine $HOME/src/strata-0.2.12/build-gfx906/strata \
  --image sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c \
  --config "$cfg" --context "$depth" --flags "$flags"
[ "$baseline" != "-" ] && set -- "$@" --baseline "$baseline"
set -- "$@" --command-text "./scripts/btnlk_serve.sh start $cfg; .venv/bin/python scripts/fix0_depth_requests.py --model $model_name --target-tokens $depth --prompt-file results/corpus-unique.txt (x2)"
python3 scripts/bench_record.py start "$@" 2>&1 | tail -1 || exit 1

if [ "$drop" = "1" ]; then
  echo "dropping page cache"
  sync
  sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' || echo "WARN cache drop failed"
fi

echo "=== run $RID config $cfg model $model_name ==="
LOG="results/btnlk-serve-$(basename "$cfg" .json).log"
OFF=0
[ -f "$LOG" ] && OFF=$(stat -c %s "$LOG")
./scripts/btnlk_serve.sh start "$cfg" || { python3 scripts/bench_record.py finish --id "$RID" --exit 1 --status failed; exit 1; }

rc=0
MAXNEW=${BTNLK_MAX_NEW:-64}
for p in p1 p2; do
  "$VENV" scripts/fix0_depth_requests.py --model "$model_name" --target-tokens "$depth" \
    --max-new "$MAXNEW" \
    --label "${label}-${p}" --prompt-file results/corpus-unique.txt || rc=$?
done

./scripts/btnlk_serve.sh stop >/dev/null 2>&1
python3 scripts/bench_record.py finish --id "$RID" --exit "$rc" 2>&1 | tail -1

# Record the engine's own per-request lines (prefill/decode/acceptance) as the run's results.
tail -c +$((OFF + 1)) "$LOG" | grep -E "strata serve: prompt [0-9]+ tokens" > "/tmp/btnlk-${RID}.lines" || true
python3 scripts/btnlk_result.py "$RID" "/tmp/btnlk-${RID}.lines" "$label" 2>&1 | tail -3
echo "RUNID=$RID"
cat "/tmp/btnlk-${RID}.lines"
