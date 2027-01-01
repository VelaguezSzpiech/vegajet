#!/bin/bash
# Private K1 adaptation: unmodified lanes/ab.sh only exercises K0. Recheck
# packed-only upload on the new baseline while testing speculative recording.
set -euo pipefail
cd "$(dirname "$0")"
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round10
M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit; K=/srv/dev-bulk/builds/qwen4-swarm/attn/k7
export TMPDIR=${O%/round10}/tmp VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_HOST_THREADS=2 VJ_Q4_MAX_ROWS=96
export VJ_Q4_MIX_UP=1 VJ_Q4_MIX_FOUR=1 VJ_Q4_MIX_BF_ROWS=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_GTT_INPUTS=1 VJ_Q4_GDN_DEFER=1 VJ_Q4_GDN_FAST=1 VJ_Q4_GTT_VERIFY=1 VJ_Q4_BACK_BATCH=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO="$K/vj_q4_attn.co"
export VJ_Q4_DRAFT_LOAD=1 VJ_Q4_DRAFT_TRIAL=1 VJ_Q4_MTP_TAILS=1 VJ_Q4_DRAFT_WARM=1 VJ_Q4_MTP_HEAD60=1 VJ_Q4_MTP_QUERY_PREFIX=1 VJ_Q4_VERIFY_WARM=1 VJ_Q4_DRAFT_MID=2 VJ_Q4_DRAFT_CO="$K/vj_q4_draft.co" VJ_Q4_DRAFT_REPORT=1
unset VJ_Q4_DRAFT_FIT VJ_Q4_COPY_ONLY VJ_Q4_AR_INT8 VJ_Q4_AR_SHARED_CELLS VJ_Q4_DRAFT_FAIR16 VJ_Q4_MTP_IQ4 VJ_Q4_DRAFT_AHEAD
[[ $(command -v gpuq) == */lanes/bin/gpuq && ! -e $O/card10.log ]]
grep -q '^PASS 2ae4565f' build10.log
grep -q '^PASS immediate vs prepared' record10.log
[[ $(grep -c '^PASS K1' control10.log) == 3 ]]
grep -q '^FINISH' sim10.log
A='env:VJ_Q4_MTP_IQ4= env:VJ_Q4_DRAFT_AHEAD= 20:1 16:1 24:1'
B='env:VJ_Q4_MTP_IQ4=1 env:VJ_Q4_DRAFT_AHEAD= 20:1 16:1 24:1'
C='env:VJ_Q4_MTP_IQ4=1 env:VJ_Q4_DRAFT_AHEAD=1 20:1 16:1 24:1'
F='env:VJ_Q4_MTP_IQ4=1 env:VJ_Q4_DRAFT_AHEAD=2 20:1 16:1 24:1'
P='env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1'
P="$P 24:0 20:0 16:0 $A $B $C $F $B $F $A $C $F $C $B $A 24:0 20:0 16:0"
gpuq run --exclusive --wait 7200 --max-sec 1100 --stop-on-disconnect --purpose qwen4-draft --desc 'At 118000 tokens, does preparing the next check during a draft improve speed for 16, 20 and 24 chats? Compare packed inputs and two prediction policies against controls with identical text.' -- bash -c 'gpuq verify || exit 1; exec nice -n19 "$@"' verify "$O/ab10" --kdir "$K" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --max-seq 122880 --cache-gb 1 --secs 5 --sustain 60 --slots 24 --ctx "$D/ctx118" --pin 1 --templog "$O/card10.temps" --plan "$P" >"$O/card10.log" 2>&1
grep -Eq '^EXACT: [1-9][0-9]* tokens compared .* 0 runs differ' "$O/card10.log"
if grep -q 'differs at' "$O/card10.log";then exit 2;fi
[[ $(grep -c ^RESULT "$O/card10.log") == 42 ]]
echo 'PASS 118K K1 / direct / IQ4 / record / price'
