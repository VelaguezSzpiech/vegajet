#!/bin/bash
# Both trace runs of the fastest mega12 selection, submitted together so that one load of the model can serve both.
cd "$(dirname "$0")"
until ! /usr/local/sbin/gpuq-card-reset --status 2>&1 | grep -q "STOPPED"; do sleep 15; done
VJ_DESC='Records when every part of an answer step runs at 1200 tokens with the fastest settings, to find what the cards wait for.' bash mega12t.sh mega12-trace-p1200 1200 trace > tmp/mega12t-1200.out 2>&1 &
sleep 4
VJ_DESC='Records when every part of an answer step runs at 16 tokens with the fastest settings, to find what the cards wait for.' bash mega12t.sh mega12-trace-p16 16 trace > tmp/mega12t-16.out 2>&1 &
wait
