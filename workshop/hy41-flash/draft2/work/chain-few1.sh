#!/bin/bash
# chain-few1.sh BUILDLOG   waits for the build, replays the arms on the CPU, writes few1-check.log. The card run follows by hand after copy1 has been evaluated.
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-few1-127.log
until grep -q '^rc ' $1 2>/dev/null; do sleep 5; done; grep -q '^rc 0' $1 || { echo "build failed"; exit 1; }
./check/replay11.sh 127 > check/replay11.out 2>&1
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && grep -qa 'MEASURED COPY' $L && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] || { echo "REPLAY NOT CLEAN"; tail -5 check/replay11.out | cut -c1-300; exit 9; }
{ grep -aE 'MEASURED (SPEC|COPY)|EXACT|address check|QUEUE|CHECK|^rc' $L; echo "simulator 3d90b9a1ce3b"; echo 'left out of bits-rk.log: 3 lines copy with 0 bytes written (wrong test buffer) and its last line; repeated with data in bits-copy.log'; grep -vE '^copy .* 0 bytes written|^FAIL$' ../../decode3/work/rk/bits-rk.log; cat ../../decode3/work/rk/bits-{copy,head,pick,q8s}.log; grep -hE 'BITS EQUAL|PASS rm|DIFFERENT' rmk/sim-*.log; } > few1-check.log
echo "lines with FAIL or DIFFERENT: $(grep -cE 'FAIL|DIFFERENT' few1-check.log)"; echo "few1-check ready"
