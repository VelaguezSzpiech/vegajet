#!/bin/bash
# waits until this lane has fewer than two waiting jobs, then submits the coldsplit check
cd "$(dirname "$0")"
sleep 20; while [ "$(gpuq status | grep -cE '"purpose": "lane-clmega-')" -ge 2 ]; do sleep 10; done
VJ_DESC='Checks whether one expert fetched late explains why the first answer step at 16 tokens differs in its last digits from later ones.' bash coldsplit.sh coldsplit-p16 16 > tmp/coldsplit.out 2>&1
