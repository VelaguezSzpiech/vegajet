#!/bin/bash
# c2sim.sh: the card probe with its real command line on the simulator (the fake device has no host allocation: host arms use the device table there)
cd "$(dirname "$0")"; while pgrep -f "bash ./fin.sh\|/bin/bash ./fin.sh" >/dev/null; do sleep 5; done
NOHOST=1 SIM_WORKERS=3 nice -n17 python3 simnew/record.py --out sim/c2.jsonl -- $PWD/card2 $PWD/card2mod 1 $PWD/fix/L4.bin $PWD/fix/L11.bin $PWD/fix/L10.bin -- $(cat arms2.txt) 2>&1 | grep -E "MEASURED|PASS|FAIL|rror" > c2sim.log; echo DONE >> c2sim.log
