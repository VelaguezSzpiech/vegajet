#!/bin/bash
set -eu
until grep -q ' set137 PASS ' NOTES.md; do sleep 8; done
bash step37.sh conv437 lin_conv_check 'q4: parallelize verify convolution, snapshots and Q/K normalization across tokens' VJ_Q4_OLD_CONV4=1
bash step37.sh router137 router_pair 'q4: share raw router input and publication counter across two experts' VJ_Q4_OLD_ROUTER1=1
bash step37.sh router437 router_check 'q4: pipeline consecutive activation rows in the check router' VJ_Q4_OLD_ROUTER4=1
bash step37.sh up137 up_wide 'q4: compute eight raw gate/up outputs in one pass on a shared activation' VJ_Q4_OLD_UP1=1
bash step37.sh slots137 slots16 'q4: reuse quantized slot activations across sixteen raw outputs' VJ_Q4_OLD_SLOTS=1
bash step37.sh gdn137 gdn_early 'q4: stagger raw state reads across normalization and recurrence at 40 VGPR' VJ_Q4_OLD_GDN1=1
bash step37.sh out137 out1_tile 'q4: share activation tiles across raw output waves including partial stripes' VJ_Q4_OLD_OUT1=1
echo COMPLETE
