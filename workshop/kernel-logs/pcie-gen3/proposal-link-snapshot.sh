#!/bin/bash
# PROPOSAL ONLY - not installed. Read-only PCIe link snapshot for the two MI50 slot links.
# Usage: pcie-link-snapshot.sh <label>    (label: early | post-amdgpu-pre-autosetup | post-autosetup | p2p-load)
# Reads only: /proc/uptime, sysfs link attributes, lspci -vv config-space dumps, one pp_dpm_pcie read per card.
# Writes only: its own output file under /run/pcie-snap (tmpfs, available before local-fs) and, when /home is
# mounted, a copy to ~user/local-ai/pcie-gen3-evidence/snapshots/.
set -u
label="${1:-manual}"
outdir=/run/pcie-snap
mkdir -p "$outdir"
up=$(cut -d' ' -f1 /proc/uptime)
f="$outdir/$(date +%Y%m%dT%H%M%S)-${up}s-${label}.txt"
HOPS="<pci-40> <pci-43> <pci-44> <pci-45> <pci-40> <pci-46> <pci-47> <pci-48>"
{
  echo "label=$label uptime=${up}s boot_id=$(cat /proc/sys/kernel/random/boot_id) date=$(date -Is)"
  echo "amdgpu_loaded=$([ -d /sys/module/amdgpu ] && echo yes || echo no)"
  for b in $HOPS; do
    d=/sys/bus/pci/devices/$b
    echo "== $b speed=$(cat $d/current_link_speed 2>/dev/null) width=x$(cat $d/current_link_width 2>/dev/null) driver=$(basename "$(readlink -f $d/driver 2>/dev/null)" 2>/dev/null)"
    lspci -vv -s "$b" 2>/dev/null | grep -E 'LnkCap:|LnkSta:|LnkCtl2:|LnkSta2:|TrErr|CESta|UESta' | sed 's/^\s*/   /'
    for a in aer_dev_correctable; do [ -r $d/$a ] && echo "   $a: $(grep -v ' 0$' $d/$a | tr '\n' ' ')"; done
  done
  for b in <pci-45> <pci-48>; do
    p=/sys/bus/pci/devices/$b/pp_dpm_pcie
    [ -r "$p" ] && { echo "== pp_dpm_pcie $b"; cat "$p"; }   # single read; no hwmon access
  done
} > "$f" 2>&1
dst=$HOME/local-ai/pcie-gen3-evidence/snapshots
if [ -d $HOME/local-ai ]; then mkdir -p "$dst" && cp -n "$outdir"/*.txt "$dst"/ 2>/dev/null; chown -R user:user "$dst" 2>/dev/null; fi
exit 0
