#!/usr/bin/env bash
set -eu
DEV=/sys/bus/pci/devices/<pci-0b>
restore() {
  rc=$?
  trap - EXIT
  printf 'auto\n' | sudo -n tee "$DEV/power_dpm_force_performance_level" >/dev/null || rc=1
  printf '0\n' | sudo -n tee "$DEV/pp_power_profile_mode" >/dev/null || rc=1
  echo "DPM_RESTORE_READBACK"
  cat "$DEV/power_dpm_force_performance_level"
  grep '\*' "$DEV/pp_power_profile_mode"
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[ ! -e $HOME/local-ai/run/TRIPPED ] && [ ! -e $HOME/local-ai/run/NO-GPU-STOP ]
[ "$(cat "$DEV/device")" = 0x66a1 ]
printf 'manual\n' | sudo -n tee "$DEV/power_dpm_force_performance_level"
printf '8\n' | sudo -n tee "$DEV/pp_dpm_sclk"
printf '2\n' | sudo -n tee "$DEV/pp_dpm_mclk"
cat "$DEV/power_dpm_force_performance_level" "$DEV/pp_dpm_sclk" "$DEV/pp_dpm_mclk"
python3 scripts/bench_record.py run --id 20261111T2159Z-203a98-dpm-lock --session 203a98 --kind config-test --purpose 'Temporary factory DPM lock sclk8/mclk2 at150W; same cache-off progress soak; auto/profile0 restored on exit' --config $HOME/local-ai/results/tuning-203a98/20261111T2159Z-203a98-dpm-lock.json --engine $HOME/src/strata-0.2.12/build-gfx906/strata -- python3 scripts/strata_tuning_trial.py --config $HOME/local-ai/results/tuning-203a98/20261111T2159Z-203a98-dpm-lock.json --out $HOME/local-ai/results/runs/20261111T2159Z-203a98-dpm-lock --cap-w 150 --soak-seconds 600
