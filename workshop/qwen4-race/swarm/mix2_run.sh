#!/bin/bash
# Router and BF16 products (MIX_FOUR, MIX_BF_ROWS) at 118K on the whole model, alternating, everything else on. Then 16 and 8 chats with one and three drafts.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
gpuq verify || exit 9
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_LOAD_MIX_PRODUCTS=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_AR_EARLY=0 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_MIX_UP=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO=$O/k7/vj_q4_attn.co
DR="env:VJ_Q4_DRAFT_LOAD=1 env:VJ_Q4_MTP_TAILS=1 env:VJ_Q4_DRAFT_FIT=1 env:VJ_Q4_MTP_HEAD60=1 env:VJ_Q4_MTP_QUERY_PREFIX=1 env:VJ_Q4_DRAFT_WARM=1 env:VJ_Q4_VERIFY_WARM=1 env:VJ_Q4_MIX_FOUR=1 env:VJ_Q4_MIX_BF_ROWS=1"
A="30:0 16:0"; X="env:VJ_Q4_MIX_FOUR=1 env:VJ_Q4_MIX_BF_ROWS=1 $A env:VJ_Q4_AR_EARLY=1 $A env:VJ_Q4_AR_EARLY= env:VJ_Q4_MIX_FOUR= env:VJ_Q4_MIX_BF_ROWS= $A"
exec $O/vj_q4_swarm38 --kdir $O/k7 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 122880 --cache-gb 1 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx118 --pin 1 --templog $D/log/mix2.temps --plan "$ON $A $X $X $DR 16:1 16:3 8:1 8:3"
