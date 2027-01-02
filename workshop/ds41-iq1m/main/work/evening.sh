#!/bin/bash
# open checks after the reboot, then the overnight verifier
cd /srv/dev/projects/ds41-iq1m; S=main/work/step/run.sh; A="VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_REPS=41"
bash $S q1 abc-base-2b 16 $A VJ_FLOW_GU_ROW1=0; bash $S q1 abc-exp-2b 16 $A; bash $S q1v3 abc-attn-2b 16 $A VJ_FLOW_GU_ROW1=0
bash $S q1 q1-x16b 16 VJ_IQ_EXACT=1; bash $S q1 q1-x1200b 1200 VJ_IQ_EXACT=1 VJ_IQ_PAUSE_SEC=45
export PLACE=$PWD/iq1s/work/place/S315.place
bash $S q1 cap315-x1200b 1200 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_EXACT=1 VJ_IQ_PAUSE_SEC=45
bash $S q1 cap315-loadb 16 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_IQ_SWEEP_REPS=61
