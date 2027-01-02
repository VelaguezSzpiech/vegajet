#!/bin/bash
# Word table from cached memory and paired mixers at 118K, off and on, then other chat counts and drafts.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
gpuq verify || exit 9
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_MOE_PAIR=0 VJ_Q4_MIX_FOUR=1 VJ_Q4_LOAD_MIX_DUO=1 VJ_Q4_MIX_BF_ROWS=1 VJ_Q4_GTT_INPUTS=1 VJ_Q4_GDN_DEFER=1 VJ_Q4_GDN_FAST=1 VJ_Q4_BACK_BATCH=1 VJ_Q4_MTP_IQ4=1 VJ_Q4_DRAFT_CO=$O/k7/vj_q4_draft.co VJ_Q4_GTT_VERIFY=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_MIX_UP=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO=$O/k7/vj_q4_attn.co
DR="env:VJ_Q4_DRAFT_LOAD=1 env:VJ_Q4_MTP_TAILS=1 env:VJ_Q4_DRAFT_MID=2 env:VJ_Q4_MTP_HEAD60=1 env:VJ_Q4_MTP_QUERY_PREFIX=1 env:VJ_Q4_DRAFT_WARM=1 env:VJ_Q4_VERIFY_WARM=1"
A="30:0 16:0"; N="env:VJ_Q4_MIX_PLE=3 env:VJ_Q4_MIX_TWINS=1 env:VJ_Q4_MIX_DOWN_XOR=1"; F="env:VJ_Q4_MIX_PLE=0 env:VJ_Q4_MIX_TWINS=0 env:VJ_Q4_MIX_DOWN_XOR=0"
exec $O/vj_q4_swarm49 --kdir $O/k7 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 122880 --cache-gb 1 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx118 --pin 1 --templog $D/log/mix3.temps --plan "$ON $F $A $N $A $F $A $N $A $F 20:0 $N 20:0 8:0 $DR env:VJ_Q4_DRAFT_AHEAD=2 $F 16:1 $N 16:1 20:1 30:0prof 16:0prof"
