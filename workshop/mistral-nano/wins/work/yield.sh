#!/bin/bash
# before a new three-card job of this session: let the others go first (agreed with the DeepSeek session, 2026-12-22 10:57)
st() { gpuq status 2>/dev/null | python3 -c "
import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit()
for j in d['jobs']: print(j['state'], j.get('purpose',''))"; }
D=/srv/dev-bulk/builds/m5n; t0=$SECONDS
while [ -e $D/.hold_mine ]; do sleep 3; done   # agreed blocks: this session starts nothing while the file exists
if [ -e $D/.dfly_first ]; then   # once: wait until dfly2-engine has really run (15 s or more on the cards) and is gone
  n=0; while [ $((SECONDS-t0)) -lt 1500 ]; do s=$(st)
    if echo "$s" | grep -q '^\(reserved\|running\) dfly2-engine'; then n=$((n+1)); elif [ $n -ge 5 ]; then break; else n=0; fi; sleep 3; done
  [ $n -ge 5 ] && echo "dfly2-engine has run" || echo "dfly2-engine did not run within 25 min; going on"; rm -f $D/.dfly_first
fi
# always: let jobs of other sessions that are already waiting start first (at most 10 min), then queue behind the running one
t0=$SECONDS; while [ $((SECONDS-t0)) -lt 600 ] && st | grep '^waiting ' | grep -qv ' m5n-'; do sleep 3; done
