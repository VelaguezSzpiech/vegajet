#!/bin/bash
# 31.5 GiB per card after the comparison: exact at 1200, then sustained steps at 16
cd /srv/dev/projects/ds41-iq1m; S=main/work/step; export PLACE=$PWD/iq1s/work/place/S315.place
bash $S/run.sh q1 cap315-x1200 1200 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_EXACT=1 VJ_IQ_PAUSE_SEC=45
bash $S/run.sh q1 cap315-load 16 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_SWEEP_REPS=61
