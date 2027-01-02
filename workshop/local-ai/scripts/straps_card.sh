#!/bin/bash
# usage: sudo straps_card.sh apply|revert IDX   (amdmemtweak index: 0=0c, 1=45, 2=48; 45 is refused)
# 2026-11-26 user-approved set (0c's verified Hynix straps): REF 32000 RFC 249 RC 36 RAS 23 RP 12 RCDRD 13.
# Stock (saved in ~/local-ai/backups/straps-20261126T172746/): RAS 29 RCDRD 16 RC 45 RP 16 REF 3900 RFC 350.
# Runtime only: amdmemtweak writes are lost at reboot. kfd idle, gpuq free; vifted + mi50-guard stopped around the write.
set -euo pipefail
A=/usr/local/sbin/amdmemtweak; mode=$1; idx=$2
declare -A BDF=([0]=<pci-0c> [2]=<pci-48>)
[[ -n "${BDF[$idx]:-}" ]] || { echo "refusing index $idx (only 0=0c, 2=48)"; exit 2; }
hdr=$($A --gpu "$idx" --current); [[ "$hdr" == *"pci:${BDF[$idx]}"* ]] || { echo "FATAL: index $idx is not ${BDF[$idx]}"; exit 1; }
[ -z "$(ls /sys/class/kfd/kfd/proc)" ] || { echo "FATAL: /dev/kfd in use"; exit 1; }
sudo -u user $HOME/.local/bin/gpuq status 2>/dev/null | head -1 | grep -q '^FREE' || { echo "FATAL: gpuq window held"; exit 1; }
case $mode in
  apply)  args=(--REF 32000 --RFC 249 --RC 36 --RAS 23 --RP 12 --RCDRD 13); want="RAS: 23|RCDRD: 13|RCAb \(RC\): 36|RPAb \(RP\): 12|REF: 32000|RFC: 249" ;;
  revert) args=(--REF 3900 --RFC 350 --RC 45 --RAS 29 --RP 16 --RCDRD 16); want="RAS: 29|RCDRD: 16|RCAb \(RC\): 45|RPAb \(RP\): 16|REF: 3900|RFC: 350" ;;
  *) echo "mode?"; exit 2 ;;
esac
others=$(for i in 0 1 2; do [ "$i" = "$idx" ] || $A --gpu $i --current | sed 1d; done | md5sum)
systemctl stop vifted mi50-guard
trap 'systemctl start mi50-guard; sleep 2; systemctl start vifted' EXIT
$A --gpu "$idx" "${args[@]}"
cur=$($A --gpu "$idx" --current)
n=$(echo "$cur" | grep -oE "$want" | sort -u | wc -l)
echo "$cur" | grep -E 'Timing (1|2|12):|RFC Timing'
[ "$n" -eq 6 ] || { echo "FATAL: readback has $n/6 expected values"; exit 3; }
after=$(for i in 0 1 2; do [ "$i" = "$idx" ] || $A --gpu $i --current | sed 1d; done | md5sum)
[ "$others" = "$after" ] || { echo "FATAL: another card's timings changed"; exit 4; }
echo "OK $mode on ${BDF[$idx]} (other cards unchanged)"
