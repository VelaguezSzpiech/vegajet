#!/bin/bash
# both replays one after the other in one simulation slot, then the comparison
cd "$(dirname "$0")"; O=/srv/dev-bulk/builds/hy41/synth/real26
for k in 0 127; do RAW=$O/raw$k.bin timeout 280 ./replay.sh $k > r$k.log 2>&1; echo "rc=$?" >> r$k.log; done
python3 -I cmp.py $O/raw0.bin $O/raw127.bin 127 > cmp.log 2>&1; cat cmp.log
