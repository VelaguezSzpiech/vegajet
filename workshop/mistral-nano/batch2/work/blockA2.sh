#!/bin/bash
# end of block A: single chat, small model and then real weights
cd /srv/dev-bulk/builds/m5n/batch2/work; G="sh ../../wins/work/gq.sh"
while pgrep -f 'batch2/work/var5.sh$' > /dev/null; do sleep 2; done
gpuq status | grep -q '"mode": "managed"' || { echo "STOPPED: gpuq not managed"; exit 1; }
$G m5n-single-small 120 bash single.sh small t13a; python3 single.py check single_small.log || { tail -3 single_small.err; echo "STOPPED: small"; exit 1; }
gpuq status | grep -q '"mode": "managed"' || { echo "STOPPED: gpuq not managed"; exit 1; }
$G m5n-single-real 295 bash single.sh real t13a; python3 single.py check single_real.log || { tail -3 single_real.err; echo "STOPPED: real"; exit 1; }
grep -h 'cards released' single_small.err single_real.err; echo "BLOCK A DONE"
