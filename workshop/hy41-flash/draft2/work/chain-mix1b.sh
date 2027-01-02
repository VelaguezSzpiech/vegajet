#!/bin/bash
# chain-mix1b.sh   replay of @mix on the CPU, wait for ram1b, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-mix1-127.log
./check/replay20.sh 127 > check/replay20.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 6 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay20.out $L | cut -c1-300; exit 9; }
echo "replay clean"
until grep -q '	ram1b	' ../../CARD-LOG.tsv; do sleep 5; done
grep '	ram1b	' ../../CARD-LOG.tsv | grep -q 'rc=0' || { echo "ram1b did not end well"; exit 8; }
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-200; }
l CARD ram1b; l LEARN 607 0 "raw order: numbers of ram1b in RACE.md; plain step 70 us from @ram MEASURED in raw1b"
l MEASURE draft2/work/cards/raw1b.log "sites 1248 us of 8396 with stamps"; l RANK sites 1248 1115 "one half of the waves idle after loading; x8 link decides the last line"; l LOOKUP "relay at one row loses (DERIVED), sending inside products refuted"
l PROVE draft2-site-mix; l CPU draft2-site-mix
exec ./mix1-run.sh mix1
