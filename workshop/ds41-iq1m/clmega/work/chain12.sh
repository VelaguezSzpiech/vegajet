#!/bin/bash
# mega12: waits for the card guard, then submits 1,200 (speed) and 16 (exactness).
cd "$(dirname "$0")"
until ! /usr/local/sbin/gpuq-card-reset --status 2>&1 | grep -q "STOPPED"; do sleep 15; done
VJ_DESC='Compares whole answer steps at 1200 tokens: today, newest build, and three new helper settings for choosing old positions, this time on processor cores kept free for it. Exact results are checked first.' bash mega12.sh mega12-p1200 1200 > tmp/mega12-p1200.out 2>&1
VJ_DESC='Checks that three new helper settings for choosing old positions leave answers at 16 tokens exact and unchanged, before they are merged.' bash mega12.sh mega12-p16 16 > tmp/mega12-p16.out 2>&1
