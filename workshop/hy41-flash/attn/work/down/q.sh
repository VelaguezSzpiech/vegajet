#!/bin/bash
# q.sh NAME PAIRS ARM : record a pulled pair (detached, waits for it), then forecast it with the pull model
cd /srv/dev/projects/hy41-flash/attn/work/down; T=/srv/dev-bulk/builds/hy41/attn/down; n=$1
setsid nohup ./fc.sh $1 $2 $3 > $n.out 2>&1 & 
for i in $(seq ${W:-50}); do sleep 5; grep -q "^PASS pair\|FAIL\|SIMULATOR" $n.log 2>/dev/null && break; done
grep "^PASS pair\|FAIL\|SIMULATOR" $n.log | cut -c1-200
