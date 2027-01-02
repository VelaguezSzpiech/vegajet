#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for i in $(seq "${1:?}" "${2:?}"); do
  if python3 -B - <<'PY'
from pathlib import Path
import struct
def count(p):
    with p.open('rb') as f:return struct.unpack('<3Q',f.read(24))[1]
a=[count(p) for p in sorted(Path('.').glob('lane?.prefix'))]
print('private prefix lengths',a,flush=True)
exit(0 if a==[249984]*10 else 1)
PY
  then exit 0; fi
  test ! -f "p$i.jsonl"
  free=$(df --output=avail -B1 .|tail -1)
  test "$free" -gt 5500000000
  gpuq explain --cards 0,1,2 >"p$i.pre"
  python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["result"]=="preflight_passed"' "p$i.pre" || { cat "p$i.pre"; exit 1; }
  gpuq run --cards 0,1,2 --power-cap 175 --max-sec 299 --wait 30 --stop-on-disconnect --purpose nano-wave --desc "Independent private Nano history fill and checkpoint at 175 W, part $i." -- bash prime.sh "p$i.jsonl" >"p$i.log" 2>&1 || { tail "p$i.log"; exit 1; }
  grep '^saved private' "p$i.log"
  grep '^cards released.* 0 errors' "p$i.log"
  sleep 6
done
