#!/usr/bin/env bash
# lease-clear.sh — clear the OMP GPU lease ONLY when this session holds it.
#
# Audit finding 9: the first version matched any `omp --resume` process, so it would (and once did)
# delete a PEER's lease — two OMP sessions run that binary, so the process name is not an identity.
#
# Two independent proofs of ownership, either is sufficient:
#   1. the lease's sessionId equals $OMP_SESSION_ID (when the variable exists);
#   2. the lease's pid is an ANCESTOR of this shell — the hook records its own pid, and any command
#      it spawns descends from it. This works even when OMP_SESSION_ID is unset.
# If neither holds, the script refuses and prints the holder.
set -u
L=${GPU_LEASE:-$HOME/.omp/run/leases/gpu.json}
[[ -f $L ]] || { echo "no lease held"; exit 0; }

ancestors=""
p=$$
while [[ -n $p && $p != 0 && $p != 1 ]]; do
  ancestors="$ancestors $p"
  p=$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)
done

read -r holder pid cmd <<<"$(python3 -c '
import json,sys
d=json.load(open(sys.argv[1]))
print(d.get("sessionId",""), d.get("pid",""), str(d.get("command",""))[:70].replace(" ","_"))
' "$L")"

mine=no
[[ -n ${OMP_SESSION_ID:-} && ${OMP_SESSION_ID:-} == "$holder" ]] && mine=yes
for a in $ancestors; do [[ $a == "$pid" ]] && mine=yes; done

if [[ $mine == yes ]]; then
  rm -f "$L" && echo "cleared: holder pid $pid (${holder:0:12}) is this session"
  exit 0
fi
echo "NOT cleared: held by session ${holder:0:12} pid $pid ($cmd) — not mine"
exit 3
