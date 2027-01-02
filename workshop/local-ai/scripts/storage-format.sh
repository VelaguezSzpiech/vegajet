#!/bin/bash
# storage-format.sh <target> — owner-run formatter for the storage unification plan
# (docs/system/STORAGE-PLAN-2026-12-04.md). The agent cannot run mkfs; the owner runs this:
#     sudo bash ~/local-ai/scripts/storage-format.sh <target>
# Safety: the drive is found by SERIAL (never by /dev name), must not be mounted, and must carry a clearance
# marker written by the agent only after it verified (sha256) that all data on it is safe elsewhere.
set -euo pipefail
CLEAR=$HOME/local-ai/run/storage-cleared
declare -A SERIAL=( [dev-bulk]=<machine-id> [ai-cold-1]=<machine-id> [ai-cold-2]=<machine-id>
                    [backup]=<machine-id> [ai-warm]=<machine-id> [ai-hot]=<machine-id> [portable]=<machine-id> )
declare -A LABEL=( [dev-bulk]=DEV-BULK [ai-cold-1]=AI-COLD-1 [ai-cold-2]=AI-COLD-2 [backup]=BACKUP
                   [ai-warm]=AI-WARM [ai-hot]=AI-HOT [portable]=PORTABLE )
T=${1:-}; [[ -n ${SERIAL[$T]:-} ]] || { echo "usage: $0 {${!SERIAL[*]}}" | tr ' ' '|'; exit 2; }
[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 2; }
DEV=""
for d in /sys/block/*; do
  n=${d##*/}; [[ $(lsblk -dno SERIAL "/dev/$n" 2>/dev/null | xargs) == "${SERIAL[$T]}" ]] && DEV=/dev/$n
done
[[ -n $DEV ]] || { echo "drive with serial ${SERIAL[$T]} not found"; exit 1; }
[[ -f $CLEAR/$T ]] || { echo "REFUSED: no clearance marker $CLEAR/$T (the agent has not verified this drive is evacuated)"; exit 1; }
if lsblk -no MOUNTPOINTS "$DEV" | grep -q .; then echo "REFUSED: $DEV has mounted partitions:"; lsblk -o NAME,MOUNTPOINTS "$DEV"; exit 1; fi
[[ $DEV == "$(findmnt -no SOURCE / | sed 's/p\?[0-9]*$//')" ]] && { echo "REFUSED: system disk"; exit 1; }
echo "About to ERASE $DEV  ($(lsblk -dno MODEL,SIZE "$DEV" | xargs), serial ${SERIAL[$T]}) -> label ${LABEL[$T]}"
lsblk -o NAME,SIZE,FSTYPE,LABEL "$DEV"
echo "Clearance note: $(cat "$CLEAR/$T")"
read -r -p "Type the label ${LABEL[$T]} to continue: " ok; [[ $ok == "${LABEL[$T]}" ]] || { echo aborted; exit 1; }
wipefs -a "$DEV"* >/dev/null 2>&1 || true
sgdisk --zap-all "$DEV" >/dev/null
if [[ $T == portable ]]; then
  sgdisk -n 1:0:0 -t 1:0700 -c 1:"${LABEL[$T]}" "$DEV" >/dev/null; partprobe "$DEV"; sleep 2
  P=$(lsblk -lno PATH "$DEV" | sed -n 2p); mkfs.exfat -L "${LABEL[$T]}" "$P"
else
  sgdisk -n 1:0:0 -t 1:8300 -c 1:"${LABEL[$T]}" "$DEV" >/dev/null; partprobe "$DEV"; sleep 2
  P=$(lsblk -lno PATH "$DEV" | sed -n 2p); mkfs.ext4 -F -L "${LABEL[$T]}" -m 0 -E lazy_itable_init=1 "$P"
fi
blkid "$P"
mv "$CLEAR/$T" "$CLEAR/$T.done-$(date +%Y%m%dT%H%M%S)"
echo "DONE: $P is ${LABEL[$T]}. Tell the agent to continue."
