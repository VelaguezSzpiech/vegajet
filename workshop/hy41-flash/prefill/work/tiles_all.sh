#!/bin/bash
# tiles_all.sh   tiles of 16 against tiles of 8, whole expert list, layers 1 to 41 at 128 rows, every bit of both sums. CPU only.
O=/srv/dev-bulk/builds/hy41/prefill/engine_v9; R=/srv/dev/projects/hy41-flash; export ASAN_OPTIONS=detect_leaks=0; cd $R/prefill/src
while pgrep -f "run10c.sh" >/dev/null; do sleep 3; done
for l in $(seq ${1:-1} 41); do SKEW=1 TILES16=1 $R/heavy.sh timeout 1200 $O/ffn_emu $l 128 || echo "rc=$? layer $l"; done
