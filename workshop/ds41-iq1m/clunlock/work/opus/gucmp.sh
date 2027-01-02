#!/bin/bash
# gucmp.sh A B LAYER: hybrid gate/up of one layer with gu_m6 object sim/gA against sim/gB, one process each
cd "$(dirname "$0")"; for v in $1 $2; do rm -f sim/g$v.bin; OUT=$PWD/sim/g$v.bin SIM_WORKERS=3 nice -n17 python3 ${SIMDIR:-simtool}/record.py --summary sim/g$v.json --out sim/g$v.jsonl -- $PWD/gu_probe $PWD/sim/g$v $PWD/fix/L$3.bin >sim/g$v.txt 2>&1; python3 units.py sim/g$v.jsonl; done; cmp sim/g$1.bin sim/g$2.bin && echo "BITS EQUAL layer $3"
