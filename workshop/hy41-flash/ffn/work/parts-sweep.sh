#!/bin/bash
# parts-sweep.sh   vj_hy41_shared_parts with 8 and 6 rows a group. Through ../../sim.sh.
B=/srv/dev-bulk/builds/hy41/ffn; cd /srv/dev/projects/hy41-flash/ffn/work; export ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$B/s3
for r in 8 6; do timeout 600 python3 -B ../../../irongate/sim/record.py --out $PWD/p-$r.jsonl -- $B/s3/parts_probe$r $B/join/mod-next $B/s3/parts$r $B/rows/real14.bin 2>&1 | /usr/bin/grep -E "^vj_|layer|PASS|FAIL"; done; echo SWEEP DONE
