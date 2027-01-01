#!/bin/bash
# bits and times of the built module d1: published simulator (proof), all row counts and shapes; then 4 and 5 rows with the calibrated scalar cache
cd "$(dirname "$0")"; N=/srv/dev-bulk/builds/ds41-iq1m-clprefill/d1/mod/vj_ds41_iq1m_dense_p8.hsaco; export SQ_HIT=2.91 SQ_M16=8.83 SQ_M64=12.8
for m in 6 3 2 4 5; do for s in 0 6; do ./run.sh old p$m$s $m $s "p8=$N:0:0"; done; for s in 1 2 4 5; do ./run.sh old p$m$s $m $s "p8=$N:0:1"; done; done
echo CALIBRATED; for m in 4 5; do for s in 0 6; do ./run.sh new f$m$s $m $s "p8=$N:0:0"; done; for s in 1 2 4 5; do ./run.sh new f$m$s $m $s "p8=$N:0:1"; done; done; echo ALLDONE
