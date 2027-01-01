#!/bin/bash
# Private K1 adaptation: stock lanes/ab.sh exercises K0 only. One model load,
# three orders for each of the 20/24-chat arms. Include warm 16-chat controls.
set -euo pipefail
cd "$(dirname "$0")"
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round8
M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit; K=/srv/dev-bulk/builds/qwen4-swarm/attn/k7
export TMPDIR=${O%/round8}/tmp VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_HOST_THREADS=2 VJ_Q4_MAX_ROWS=96
export VJ_Q4_MIX_UP=1 VJ_Q4_MIX_FOUR=1 VJ_Q4_MIX_BF_ROWS=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_GTT_INPUTS=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO="$K/vj_q4_attn.co"
export VJ_Q4_DRAFT_LOAD=1 VJ_Q4_DRAFT_TRIAL=1 VJ_Q4_MTP_TAILS=1 VJ_Q4_DRAFT_WARM=1 VJ_Q4_MTP_HEAD60=1 VJ_Q4_MTP_QUERY_PREFIX=1 VJ_Q4_VERIFY_WARM=1
unset VJ_Q4_DRAFT_FIT VJ_Q4_COPY_ONLY VJ_Q4_AR_INT8 VJ_Q4_AR_SHARED_CELLS VJ_Q4_DRAFT_MID VJ_Q4_DRAFT_FAIR16 VJ_Q4_DRAFT_TEST32 VJ_Q4_GDN_DEFER
[[ $(command -v gpuq) == */lanes/bin/gpuq && ! -e $O/card8.log ]]
grep -q '^PASS 7b4950f9' build8.log
grep -q '^PASS' test32.log
grep -q '^cap 96: 6000 checks, .*PASS' plan8.log
[[ $(grep -c PASS churn8.log) == 9 ]]
grep -q '^FINISH' sim8.log
A='env:VJ_Q4_DRAFT_MID= 20:1 24:1'
B='env:VJ_Q4_DRAFT_MID=1 20:1 24:1'
C='env:VJ_Q4_DRAFT_MID=2 20:1 24:1'
S='env:VJ_Q4_DRAFT_MID= 16:1 env:VJ_Q4_DRAFT_TEST32=1 16:1 env:VJ_Q4_DRAFT_TEST32= env:VJ_Q4_DRAFT_FAIR16=1 16:1 env:VJ_Q4_DRAFT_FIT=1 16:1 env:VJ_Q4_DRAFT_FAIR16= env:VJ_Q4_DRAFT_TEST32=1 16:1 env:VJ_Q4_DRAFT_TEST32= env:VJ_Q4_DRAFT_FIT='
P='env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1'
P="$P 24:0 20:0 16:0 $A $B $C $S $B $C $A $C $A $B $S 24:0 20:0 16:0"
gpuq run --exclusive --wait 7200 --max-sec 1100 --stop-on-disconnect --purpose qwen4-draft --desc 'At 118000 tokens, can shifting draft slots raise the slowest of 20 and 24 chats without hurting the average or changing text? Separate the 16-chat row limit from online price fitting.' -- bash -c 'gpuq verify || exit 1; exec nice -n19 "$@"' verify "$O/ab8" --kdir "$K" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --max-seq 122880 --cache-gb 1 --secs 6 --sustain 60 --slots 24 --ctx "$D/ctx118" --pin 1 --templog "$O/card8.temps" --plan "$P" >"$O/card8.log" 2>&1
grep -Eq '^EXACT: [1-9][0-9]* tokens compared .* 0 runs differ' "$O/card8.log"
[[ $(grep -c ^RESULT "$O/card8.log") == 34 ]]
echo 'PASS 118K K1 / swap / price / cap / fit'
