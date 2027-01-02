#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/dspark/work
PACK=/srv/ai/work/ds41-1214-dspark-q3/pack-0000.vjdata
run1(){ local IN=$1 OUT=$2; echo "=== $IN"; SKIPCHECK=1 NOTIME=1 WRITEX=$OUT ./hs/body_hits ./hs_old "$IN" "$PACK" ./ref/idx.txt ./hs 2>&1 | tail -3; }
run1 /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in_code1 hits_code1
run1 /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in_prose1 hits_prose1
run1 ./mkin_code1t hits_th_code1
run1 ./mkin_prose1t hits_th_prose1
