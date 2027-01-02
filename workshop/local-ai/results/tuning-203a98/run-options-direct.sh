#!/usr/bin/env bash
set -eu
for rid in 20261111T2132Z-203a98-opt-baseline 20261111T2132Z-203a98-opt-adapt4 20261111T2132Z-203a98-opt-swizzle 20261111T2132Z-203a98-opt-reduce12 20261111T2132Z-203a98-opt-gr-split 20261111T2132Z-203a98-opt-cpu-share 20261111T2132Z-203a98-opt-kv-q4 20261111T2132Z-203a98-opt-kv-stream 20261111T2132Z-203a98-opt-lookup-chain2 20261111T2132Z-203a98-opt-lookup-max6 20261111T2132Z-203a98-opt-prefill8192 20261111T2132Z-203a98-opt-batch2 20261111T2132Z-203a98-opt-stream-batch2; do
  if [ -e run/TRIPPED ] || [ -e run/NO-GPU-STOP ]; then exit 1; fi
  sleep 3
  cfg="$HOME/local-ai/results/tuning-203a98/$rid.json"
  out="$HOME/local-ai/results/runs/$rid"
  rc=0
  python3 scripts/bench_record.py run --id "$rid" --session 203a98 --kind config-test --purpose "Isolated option smoke; repeated energy and long-context validation required before promotion" --config "$cfg" --engine $HOME/src/strata-0.2.12/build-gfx906/strata -- env PYTHONPATH=$HOME/local-ai/scripts python3 $HOME/local-ai/results/tuning-203a98/verified-worker-runner.py --config "$cfg" --out "$out" || rc=$?
  if [ "$rc" -ne 0 ]; then
    safety=0
    if [ -e run/TRIPPED ] || [ -e run/NO-GPU-STOP ]; then safety=1; fi
    reason=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("reason") or "")' "$out/verdict.json") || exit 1
    case "$reason" in "cleanup failed"*) safety=1 ;; esac
    python3 scripts/bench_record.py result --id "$rid" --verdict "REJECT/INCONCLUSIVE: trial failed; safety_stop=$safety; see verdict.json" --correctness "See exact trial verdict"
    if [ "$safety" -eq 1 ]; then exit "$rc"; fi
    continue
  fi
  python3 scripts/bench_record.py result --id "$rid" --verdict "SMOKE PASS only; not promoted; follow-up correctness, energy and repeats pending" --correctness "Exact JSON smoke gate; not general quality proof"
done
