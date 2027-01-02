#!/bin/bash
# usage: sudo set_vmax_990.sh apply|revert   (2026-11-26, user-approved: MaxVoltageGfx 3960 = 990 mV on 0c + 48; 45 stays 4100)
set -euo pipefail
C=/etc/systemd/system/mi50-autosetup.service.d/10-first-3card-boot.conf
[ -z "$(ls /sys/class/kfd/kfd/proc)" ] || { echo "FATAL: /dev/kfd in use"; exit 1; }
gq=$(sudo -u user $HOME/.local/bin/gpuq status 2>/dev/null); [[ "$gq" == FREE* ]] || { echo "FATAL: gpuq window held"; exit 1; }
cp -p "$C" "$C.pre-vmax-$(date +%H%M%S)"
sed -i '/^Environment=MI50_VMAX_BDF_OVERRIDES=/d' "$C"
[ "$1" = apply ] && echo 'Environment=MI50_VMAX_BDF_OVERRIDES=<pci-0c>=3960,<pci-48>=3960' >> "$C"
systemctl daemon-reload
systemctl stop vifted mi50-guard
trap 'systemctl start mi50-guard; sleep 2; systemctl start vifted' EXIT
systemctl restart mi50-autosetup
for b in 0c 45 48; do p=/sys/bus/pci/devices/0000:$b:00.0
  echo "$b vmax=$(/usr/local/bin/upp -p $p/pp_table get smcPPTable/MaxVoltageGfx | tr -d ' \n') mclk=$(grep '\*' $p/pp_dpm_mclk | awk '{print $2}') cap=$(cat $p/hwmon/hwmon*/power1_cap)"
done
t0=$(/usr/local/sbin/amdmemtweak --gpu 0 --current); echo "0c timings: $(echo "$t0" | grep -oE 'RAS: [0-9]+|RCDRD: [0-9]+|REF: [0-9]+|RFC: [0-9]+' | tr '\n' ' ')"
