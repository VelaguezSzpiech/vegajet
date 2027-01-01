#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/dspark/work
./hs/body_v2_diag ./hs_old /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in /srv/ai/work/ds41-1214-dspark-q3/pack-0000.vjdata ./ref/idx.txt ./hs > diag_free.out 2>&1
echo free_rc=$?
FORCE=1 ./hs/body_v2_diag ./hs_old /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in /srv/ai/work/ds41-1214-dspark-q3/pack-0000.vjdata ./ref/idx.txt ./hs > diag_force.out 2>&1
echo force_rc=$?
grep -E "MEASURED (O routes|N routes|parity|body)" diag_free.out
grep -E "MEASURED (O routes|N routes|parity|body)" diag_force.out
