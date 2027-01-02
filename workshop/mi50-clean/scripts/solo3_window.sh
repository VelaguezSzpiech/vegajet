#!/bin/bash
# gpuq window body (2026-11-26): 14 s looped solo --soak on 45 (1000), 48 (1000), 0c (1140); stop at first failure.
set -uo pipefail
S=$MNT/coding/projects/mi50-clean/scripts/solo_soak_one.sh
for spec in "1 <pci-45> 4500" "2 <pci-48> 4800" "0 <pci-0c> c00"; do
  set -- $spec
  bash $S "$1" "$2" "$3" --fill-chunk-mib 256; rc=$?; [ $rc -eq 3 ] && { echo "STOP: $2 hard abort"; exit 1; }; [ $rc -ne 0 ] && echo "NOTE: $2 rc=$rc (continuing)"
done
