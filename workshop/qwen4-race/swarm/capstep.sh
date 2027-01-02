#!/bin/bash
# Power cap steps for ONE queue job of this project (owner's yes, 2026-12-25). Runs outside the job. 100 to 200 W only, 200 W at the end
# whatever happens; a system timer restores it as well if this script is killed.   capstep.sh DIR GPUQ_PURPOSE
set -uo pipefail
DIR=$1; PURPOSE=$2; S=/sys/bus/pci/devices; B=/usr/local/libexec/gpuq/broker.py; armed=0
caps() { for c in 0c 45 48; do cat $S/0000:$c:00.0/hwmon/hwmon*/power1_cap; done | sort -u; }
restore() { sudo -n /usr/local/sbin/mi50-power-cap 200; sudo -n systemctl stop qwen4-cap-back.timer 2>/dev/null; }
mine() { gpuq status | python3 -c 'import json,sys; sys.exit(not any(j["purpose"]==sys.argv[1] and j["state"]=="reserved" for j in json.load(sys.stdin)["jobs"]))' "$PURPOSE"; }
# The RUNNING monitor must know the range: new file installed, and the service started after that.
ready() { grep -q '^CAP_MIN, CAP_MAX = 100_000_000, 200_000_000' $B && [ "$(date -d "$(systemctl show gpuq-safety -p ActiveEnterTimestamp --value)" +%s)" -ge "$(stat -c %Z $B)" ]; }
rm -f $DIR/want $DIR/have
trap '[ $armed = 1 ] && restore' EXIT; trap 'exit 1' INT TERM HUP
while [ ! -e $DIR/stop ]; do
  if [ -s $DIR/want ] && [ "$(cat $DIR/want)" != "$(cat $DIR/have 2>/dev/null)" ]; then
    n=$(cat $DIR/want); [[ $n =~ ^[0-9]{3}$ && $n -ge 100 && $n -le 200 ]] || { echo "refused $n W"; exit 1; }
    mine || { echo "not my reservation"; exit 1; }
    ready || { echo "monitor does not accept other caps yet"; exit 1; }
    if [ $armed = 0 ]; then
      sudo -n systemd-run --quiet --collect --unit=qwen4-cap-back --on-active=600 /usr/local/sbin/mi50-power-cap 200 || { echo "no safety timer"; exit 1; }; armed=1
    fi
    sudo -n /usr/local/sbin/mi50-power-cap $n && [ "$(caps)" = "${n}000000" ] || { echo "$n W failed"; exit 1; }
    echo "$(date +%s) $n W set"; echo $n > $DIR/have
  fi
  sleep 0.2
done
