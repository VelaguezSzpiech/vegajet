#!/bin/bash
# chain-full1.sh   replay with the threshold of full1-run.sh, then the card run if nothing was refused
cd /srv/dev/projects/hy41-flash/draft2/work; ./check/replay9.sh 127 > check/replay9.out 2>&1; L=check/replay-full1-127.log
tail -14 check/replay9.out | cut -c1-260
grep -q '^rc=0$' $L && grep -q 'spec-conf 0.80' full1-run.sh && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L || { echo "REPLAY NOT CLEAN: card run not submitted"; exit 9; }
[ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] || { echo "REPLAY: bits differ, not submitted"; exit 9; }
grep -aE 'MEASURED SPEC|ROWS entry|EXACT|address check|QUEUE|CHECK|^rc' $L > full1-check.log
exec ./full1-run.sh full1
