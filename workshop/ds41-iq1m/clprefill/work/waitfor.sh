#!/bin/bash
# waitfor.sh RUN...   Returns when one of the runs has finished, or after 170 s; prints its result lines.
cd /srv/dev/projects/ds41-iq1m/clprefill/work
for i in $(seq 1 17); do for n in "$@"; do if grep -qs "peak memory" cards/$n.log && [ ! -e tmp/seen-$n ]; then touch tmp/seen-$n; echo "== $n"; grep -E "MEASURED|FAIL|PASS|needle|stopped|error" cards/$n.log | grep -v "RAM startup\|stats_\|MEASURED part" | cut -c1-330; exit; fi; done; sleep 10; done
gpuq status 2>/dev/null | python3 -I -c "
import sys,json
d=json.load(sys.stdin)
for i,j in enumerate(d['jobs']):
  if i<1 or 'clprefill' in j['purpose']: print(i,j['state'],j['cards'],j['purpose'],j.get('state_age_sec'))
print(len(d['jobs']),d['mode'])"
