#!/bin/bash
set -eu
until test -s mid45.rc; do sleep 8; done
grep -qx 0 mid45.rc
bash step42.sh values45 '^vj_q4_values_first$' 'q4: issue first raw attention value quartet ahead of the maximum reduction' VJ_Q4_OLD_VALUES1=1
bash step42.sh out45 '^vj_q4_out1_full$' 'q4: redirect padded lanes of raw output projection instead of masking each load' VJ_Q4_OLD_OUT_MASK=1
bash step42.sh head45 '^vj_q4_head_retain$' 'q4: keep raw Q6K head activation in registers across vocabulary rows' VJ_Q4_OLD_HEAD_LDS=1
bash step42.sh set45 '^vj_q4_set1_eight$' 'q4: dispatch raw sibling projections in eight independent waves per group' VJ_Q4_OLD_SET_GROUPS=1
bash step42.sh norm45 '^vj_q4_norm_q8$' 'q4: overlap independent embedding and hidden norms in the draft' VJ_Q4_OLD_DRAFT_NORMS=1
bash step42.sh fc45 '^vj_q4_norm_q8$' 'q4: overlap draft projections after both norms complete' VJ_Q4_OLD_DRAFT_FC=1
bash step42.sh pool45 '^vj_q4_attn_scores$' 'q4: run dense scores beside independent index pooling' VJ_Q4_OLD_POOL_ORDER=1
