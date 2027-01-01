#!/bin/bash
# chain-raw1.sh   plain decoding: whole-model replay on the CPU, then the timeline on the cards
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-raw1-127.log
./check/replay19.sh 127 > check/replay19.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 6 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay19.out $L | cut -c1-300; exit 9; }
echo "replay clean"; exec ./raw1-run.sh raw1
