#!/bin/bash
# Core clock steps for ONE queue job of this project. Runs outside the job, because a queue job has no rights to do it.
# Changes only the core clock level (power cap, memory clock, heat limits stay). Restores "high" at the end, whatever happens;
# a separate system timer restores it as well if this script is killed.   clockstep.sh DIR GPUQ_PURPOSE
set -uo pipefail
DIR=$1; PURPOSE=$2; CARDS="<pci-0c> <pci-45> <pci-48>"; S=/sys/bus/pci/devices
restore() { for c in $CARDS; do echo high | sudo -n tee $S/$c/power_dpm_force_performance_level >/dev/null; done
  for c in $CARDS; do echo "restored $c: $(cat $S/$c/power_dpm_force_performance_level) $(grep -c '1140Mhz \*' $S/$c/pp_dpm_mclk)"; done; sudo -n systemctl stop qwen4-clock-back.timer 2>/dev/null; }
mine() { gpuq status | python3 -c 'import json,sys; sys.exit(not any(j["purpose"]==sys.argv[1] and j["state"] in ("reserved","running","active") for j in json.load(sys.stdin)["jobs"]))' "$PURPOSE"; }
rm -f $DIR/want $DIR/have; armed=0
trap '[ $armed = 1 ] && restore' EXIT; trap 'exit 1' INT TERM HUP
while [ ! -e $DIR/stop ]; do
  if [ -s $DIR/want ] && [ "$(cat $DIR/want)" != "$(cat $DIR/have 2>/dev/null)" ]; then
    n=$(cat $DIR/want); [[ $n =~ ^[4-8]$ ]] || { echo "refused level $n"; exit 1; }
    mine || { echo "not my reservation"; exit 1; }
    if [ $armed = 0 ]; then
      sudo -n systemd-run --quiet --collect --unit=qwen4-clock-back --on-active=600 /bin/sh -c "for c in $CARDS; do echo high > $S/\$c/power_dpm_force_performance_level; done" || { echo "no safety timer"; exit 1; }
      armed=1
    fi
    ok=1
    for c in $CARDS; do
      if [ $n = 8 ]; then echo high | sudo -n tee $S/$c/power_dpm_force_performance_level >/dev/null || ok=0
      else echo manual | sudo -n tee $S/$c/power_dpm_force_performance_level >/dev/null && echo $n | sudo -n tee $S/$c/pp_dpm_sclk >/dev/null || ok=0; fi
      grep -q '1140Mhz \*' $S/$c/pp_dpm_mclk || { echo "$c memory clock moved: $(grep '\*' $S/$c/pp_dpm_mclk)"; ok=0; }
      [ "$(cat $S/$c/hwmon/hwmon*/power1_cap)" = 200000000 ] || { echo "$c cap moved"; ok=0; }
    done
    [ $ok = 1 ] || { echo "level $n failed, going back"; exit 1; }
    echo "$(date +%s) level $n set"; echo $n > $DIR/have
  fi
  sleep 0.2
done
