#!/bin/bash
# after.sh PID: engine build with the merged tree, then (when final.sh has ended) the card probe with the new log lines
cd "$(dirname "$0")"
bash build.sh gurows3 /srv/dev/projects/ds41-iq1m/clunlock/work/mod/gur3
while kill -0 $1 2>/dev/null; do sleep 10; done
bash card4_build.sh; echo "card4 rc=$?"; strings card4 | grep -E "ran launches"; echo AFTER DONE
