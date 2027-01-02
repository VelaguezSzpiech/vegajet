#!/usr/bin/env bash
# Exact owned diagnostic only. External supervisor fallback, independent of Python cleanup.
timeout 5 sudo -n docker rm -f ornith-arm-strata-clockdiag-7b972e-65536 >/dev/null 2>&1
printf 'auto\n' | timeout 5 sudo -n tee /sys/bus/pci/devices/<pci-0b>/power_dpm_force_performance_level >/dev/null
