#!/bin/bash
# open4.sh   coordinator: replay of krow4 at the start address of the fault; only if clean: clear the guard with that proof, open the lane, run krow4b
cd /srv/dev/projects/hy41-flash/split/work/krow; L=replay-4-62-1.log
./replay-4.sh 62 > replay-4.out 2>&1
grep -q '^rc=0$' $L && grep -aq 'address check: .* PASS' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && [ "$(grep -ac '^EXACT.*: 0 of' $L)" -ge 8 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L || { echo "REPLAY NOT CLEAN"; tail -n 8 replay-4.out | cut -c1-300; exit 9; }
sudo -n python3 -I /usr/local/libexec/gpuq/faultguard.py clear mnt@coding@projects@hy41-flash@split@work@krow --cause "Known start-up fault, not a kernel of this lane: 01:04:52 CPF read of the queue control page 0x1f2344000000 on card 0 (argument ring - 2 MiB), rptr 0 wptr 2, first upload, no kernel had run. Replay of load and all five arms at the same start address (slide 62): all launch addresses PASS, no call refused. The VA slide was on, so it does not prevent this fault." --proof $PWD/$L || exit 8
[ -f ../NO-CARDS ] && mv ../NO-CARDS ../NO-CARDS.cleared-krow4
cd ../../..; VJ_LANE=split ./card.sh explain krow4 "known start-up fault of card 0 at the first upload, before any kernel; replay at the same start address clean" 2>&1 | tail -1
cd split/work/krow; ./krow4-run.sh krow4b > cards/krow4b.out 2>&1
tail -n 1 ../../../CARD-LOG.tsv | cut -c1-120; tail -n 2 cards/krow4b.out | cut -c1-200
grep -aE 'MEASURED SPEC (entry|parts)|^EXACT|FATAL|host before the first|address check' ../cards/krow4b.log | cut -c1-330
