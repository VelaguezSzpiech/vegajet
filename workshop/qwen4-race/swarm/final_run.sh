#!/bin/bash
# final_run.sh NAME "what this decides" "PLAN" [bench arguments]: one 118K load of the version of 27 December, exact unless PLAN switches turbo on.
# Turbo (changes words, passed the strict quality check): put "env:VJ_Q4_GDN_HALF=1 env:VJ_Q4_ATTN_BUDGET=512" into PLAN. $DR = drafts, for 8 chats or fewer add env:VJ_Q4_DRAFT_FIT=1.
D=/srv/dev/projects/qwen4-race/swarm; K=/srv/dev-bulk/builds/qwen4-swarm/attn/k10
START="VJ_Q4_ROW_OWNER=9 VJ_Q4_MAX_ROWS=64 VJ_Q4_MOE_WIDE=1 VJ_Q4_GDN_CHECK=2 VJ_Q4_GDN_CHECK_CO=$K/vj_q4_gdn_check.co VJ_Q4_GDN_HALF=0 VJ_Q4_GDN_HALF_CO=$K/vj_q4_gdn_half.co VJ_Q4_CHECK_HALF_CO=$K/vj_q4_check_half.co $EXTRA" \
PROG=/srv/dev-bulk/builds/qwen4-swarm/attn/vj_q4_swarm_final KDIR=$K exec $D/wave.sh "$1" "$2" "$3" --texts $D/quality/reference-texts.bin "${@:4}"
