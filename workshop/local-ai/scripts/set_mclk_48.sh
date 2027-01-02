#!/bin/bash
# usage: sudo set_mclk_48.sh MHZ   (2026-11-26 Phase 2, user-approved: step <pci-48> MCLK 1000 -> 1080 -> 1140)
# G-SF-12: kfd idle, gpuq free; stop vifted (blower goes to full airflow) and mi50-guard around the pp_table write.
set -euo pipefail
MHZ=$1; [[ $MHZ =~ ^(1000|1080|1140)$ ]] || { echo "MHZ must be 1000, 1080 or 1140"; exit 2; }
C=/etc/systemd/system/mi50-autosetup.service.d/10-first-3card-boot.conf
[ -z "$(ls /sys/class/kfd/kfd/proc)" ] || { echo "FATAL: /dev/kfd in use"; exit 1; }
sudo -u user $HOME/.local/bin/gpuq status 2>/dev/null | head -1 | grep -q '^FREE' || { echo "FATAL: gpuq window held"; exit 1; }
[ ! -e $HOME/local-ai/run/TRIPPED ] || { echo "FATAL: TRIPPED"; exit 1; }
cp -p "$C" "$C.pre-48-$MHZ-$(date +%H%M%S)"
sed -i "s|^Environment=MI50_MCLK_BDF_OVERRIDES=.*|Environment=MI50_MCLK_BDF_OVERRIDES=<pci-45>=1140,<pci-48>=$MHZ|" "$C"
systemctl daemon-reload
systemctl stop vifted mi50-guard
trap 'systemctl start mi50-guard; sleep 2; systemctl start vifted' EXIT
systemctl restart mi50-autosetup
journalctl -u mi50-autosetup -n 12 --no-pager | grep -E 'card3|complete|FATAL' | cut -c60-230
for b in 0c 45 48; do p=/sys/bus/pci/devices/0000:$b:00.0
  echo "$b mclk=$(grep '\*' $p/pp_dpm_mclk | awk '{print $2}') cap=$(cat $p/hwmon/hwmon*/power1_cap) vmax=$(/usr/local/bin/upp -p $p/pp_table get smcPPTable/MaxVoltageGfx | tr -d ' \n')"
done
grep '\*' /sys/bus/pci/devices/<pci-48>/pp_dpm_mclk | grep -q "${MHZ}Mhz" || { echo "FATAL: 48 MCLK readback != $MHZ"; exit 3; }
echo "OK <pci-48> MCLK=$MHZ"
