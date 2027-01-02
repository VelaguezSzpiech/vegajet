#!/usr/bin/env bash
set -eu
logger_pid=
restore() {
 rc=$?
 trap - EXIT
 if [ -n "$logger_pid" ]; then kill "$logger_pid" 2>/dev/null || true; wait "$logger_pid" 2>/dev/null || true; fi
 sudo -n /usr/local/sbin/mi50-power-cap 150 || rc=1
 echo RESTORED_CAP_READBACK
 cat /sys/bus/pci/devices/<pci-0b>/hwmon/hwmon*/power1_cap
 exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[ ! -e $HOME/local-ai/run/TRIPPED ] && [ ! -e $HOME/local-ai/run/NO-GPU-STOP ]
sudo -n /usr/local/sbin/mi50-power-cap 200
python3 $HOME/local-ai/run/log-all-metrics-203a98.py $HOME/local-ai/results/tuning-203a98/20261111T2229Z-203a98-approved200w-r1-host-metrics.jsonl --seconds 900 &
logger_pid=$!
python3 scripts/bench_record.py run --id 20261111T2229Z-203a98-approved200w-r1 --session 203a98 --kind soak --purpose 'User approved ONE temporary200W clock-discriminator; unchanged workload/thermal limits; restore150W on exit' --config $HOME/local-ai/results/tuning-203a98/20261111T2229Z-203a98-approved200w-r1.json --engine $HOME/src/strata-0.2.12/build-gfx906/strata --cap-approved '2026-11-11 user selected Allow one 200 W test: target10min, unchanged safety, restore150W; previous attempt refused before inference' -- env PYTHONPATH=$HOME/local-ai/scripts python3 $HOME/local-ai/results/tuning-203a98/20261111T2229Z-203a98-approved200w-runner.py --config $HOME/local-ai/results/tuning-203a98/20261111T2229Z-203a98-approved200w-r1.json --out $HOME/local-ai/results/runs/20261111T2229Z-203a98-approved200w-r1 --cap-w 200 --soak-seconds 600
