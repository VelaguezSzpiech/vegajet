#!/bin/bash
cd /srv/dev/projects/hy41-flash/draft/work/tree; X=/srv/dev-bulk/builds/hy41/ref/golden/exact; N=/srv/dev-bulk/builds/hy41/ffn/golden/new
for t in en:$X/draft_en code:$X/draft_code tool:$N/draft_tool de:$N/draft_de; do n=${t%%:*}; for p in 0 1; do ../../../sim.sh env OPENBLAS_NUM_THREADS=4 timeout 900 /srv/dev/opt/faster-whisper/bin/python3 -B dump.py $n ${t#*:} $n-$p.npz $p > $n-$p.log 2>&1; echo "rc=$?" >> $n-$p.log; done; done
