#!/bin/bash
# csarows_probe.sh NAME : ONE one-card run on card 0. First 15 instruction forms alone (stops there if one is wrong), then the attention core old against new, every output bit,
# then us per launch old, new, old, new, old in one load: six and three rows (24 heads) at 1,200 and at the 1M overlap, five, four and two rows and 16 heads once each. About 20 s of card time (ESTIMATE).
W=/srv/dev/projects/ds41-iq1m/clctx/work; cd $W/../src; C=$W/csa
exec /srv/dev/projects/ds41-iq1m/card.sh -c 0 -t 120 -p csarows -d "Checks a new attention core for two to six rows against the present one: every output bit, and time per launch, on one card" "$1" -- \
 env FORMS=$C/forms.hsaco REPS=${REPS:-400} $C/rows_card $W/mod/t1/vj_ds41_iq1m_csa_m6_f32.hsaco $W/mod/${MOD:-r3}/vj_ds41_iq1m_csa_rows.hsaco \
 6,24,20,1200 3,24,20,1200 6,24,512,1047920 3,24,512,1047920 6,16,20,1200 3,16,20,1200 2,24,20,1200 4,24,20,1200 5,24,20,1200 5,24,512,1047920
