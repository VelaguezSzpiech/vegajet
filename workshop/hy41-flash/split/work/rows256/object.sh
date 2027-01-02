#!/bin/bash
# object.sh   the built relay module at 256 rows: tags 5 and close to the end, 128 and 64 rows in boxes for 256, order of loads and stores of each wave
cd "$(dirname "$0")"; R=/srv/dev/projects/hy41-flash; export OBJECT=/srv/dev-bulk/builds/hy41/split10/r256/mod/vj_hy41_prefill_relay.hsaco; P=$R/plain/work/rows128/object.py; sha256sum $OBJECT $P
s="$R/sim.sh timeout 1700 python3 -B $P"; $s 256 5; $s 256 0xFFFFFFFE; MAXN=256 $s 128 9; MAXN=256 $s 64 9; ORDER=1 $s 256 5; echo DONE
