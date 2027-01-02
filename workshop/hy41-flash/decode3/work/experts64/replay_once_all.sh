#!/bin/bash
# replay_one_all.sh   five layers, two batches, made-up lists eu0..ed4; one after the other
W=$(cd "$(dirname "$0")" && pwd); O=/srv/dev-bulk/builds/hy41/decode3/once; for l in 20:0u 30:0u 20:0d 30:0d 10:0u 10:0d 3:0u 3:0d 17:0u 17:0d 20:6u 20:6d 30:6u 30:6d 20:eu0 20:eu1 20:eu2 20:eu3 20:eu4 30:ed0 30:ed1 30:ed2 30:ed3 30:ed4; do f=replay_${l%:*}_${l#*:}.log; for k in 1 2 3; do $W/replay_once.sh ${l%:*} $f ${l#*:}; grep -q "^rc=0" $O/$f && break; done; done
