#!/usr/bin/env bash
# Shared MI50 sysfs resolution. Source this; do not hard-code card0/hwmon7.
# Exports MI50_PCI, MI50_CARD, MI50_HWMON, MI50_DPM, MI50_CAP, MI50_VRAM_USED.
set -u
MI50_PCI=""
for d in /sys/bus/pci/devices/*; do
  [[ -r $d/vendor && -r $d/device ]] || continue
  if [[ $(cat "$d/vendor") == 0x1002 && $(cat "$d/device") == 0x66a1 ]]; then MI50_PCI=$d; break; fi
done
[[ -n $MI50_PCI ]] || { echo "MI50 (1002:66a1) not found" >&2; return 1 2>/dev/null || exit 1; }
MI50_CARD=$(ls -d "$MI50_PCI"/drm/card[0-9]* 2>/dev/null | head -1)
[[ -n $MI50_CARD ]] || { echo "MI50 DRM card not found under $MI50_PCI" >&2; return 1 2>/dev/null || exit 1; }
MI50_HWMON=$(ls -d "$MI50_CARD"/device/hwmon/hwmon* 2>/dev/null | head -1)
MI50_DPM=$MI50_PCI/power_dpm_force_performance_level
MI50_CAP=$MI50_HWMON/power1_cap
MI50_VRAM_USED=$MI50_PCI/mem_info_vram_used
export MI50_PCI MI50_CARD MI50_HWMON MI50_DPM MI50_CAP MI50_VRAM_USED
