#!/bin/bash
# one background wait: returns when any of my named logs has finished
cd /srv/dev/projects/ds41-iq1m/cldraft/work/cards
while :; do for n in "$@"; do grep -qa 'peak memory\|queue timeout' $n.log 2>/dev/null && { echo "done: $n"; grep -aE 'SPEC|REPEAT|FAIL|peak|timeout|refused' $n.log | cut -c1-430; exit; }; done; sleep 10; done
