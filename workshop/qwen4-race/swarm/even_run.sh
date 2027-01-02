#!/bin/bash
# Same answers at every number of chats with the split exchange, 118K? And fair drafts at 16 chats against one draft.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
gpuq verify || exit 9
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_MIX_FOUR=1 VJ_Q4_MIX_BF_ROWS=1 VJ_Q4_GTT_INPUTS=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_MIX_UP=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO=$O/k7/vj_q4_attn.co
DR="env:VJ_Q4_DRAFT_LOAD=1 env:VJ_Q4_MTP_TAILS=1 env:VJ_Q4_DRAFT_FIT=1 env:VJ_Q4_MTP_HEAD60=1 env:VJ_Q4_MTP_QUERY_PREFIX=1 env:VJ_Q4_DRAFT_WARM=1 env:VJ_Q4_VERIFY_WARM=1"
A="30:0 16:0"; X="env:VJ_Q4_GTT_INPUTS=1 $A env:VJ_Q4_GTT_INPUTS=1 $A"
exec $O/vj_q4_swarm41 --kdir $O/k7 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 122880 --cache-gb 1 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx118 --pin 1 --templog $D/log/even.temps --plan "$ON 16:0 8:0 4:0 1:0 $DR 8:3 4:3 16:1 env:VJ_Q4_DRAFT_FAIR16=1 16:1 env:VJ_Q4_DRAFT_FAIR16= 16:1 env:VJ_Q4_DRAFT_FAIR16=1 16:1"
