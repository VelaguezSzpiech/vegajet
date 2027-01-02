#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/attn
BASE=/srv/dev/projects/ds41-iq1m/main/work/step/ov_26c75802
OURS=/srv/dev/projects/ds41-iq1m/attn/work/step/v12a
A="VJ_IQ_SWEEP_REPS=41"
./work/whole_run.sh $BASE w37-base16 16 $A
./work/whole_run.sh $OURS w37-ours16 16 $A
./work/whole_run.sh $BASE w37-base1200 1200 $A
./work/whole_run.sh $OURS w37-ours1200 1200 $A
./work/whole_run.sh $OURS w37-ours16-exact 16 VJ_IQ_EXACT=1
./work/whole_run.sh $OURS w37-ours1200-exact 1200 VJ_IQ_EXACT=1
