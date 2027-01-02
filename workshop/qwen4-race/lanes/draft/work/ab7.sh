#!/bin/bash
# K3 variant of lanes/ab.sh: the stock plan only uses K0, which never calls BatchChats.
set -euo pipefail
cd "$(dirname "$0")"
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round7
M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit; K=/srv/dev-bulk/builds/qwen4-swarm/attn/k7
export TMPDIR=${O%/round7}/tmp VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_HOST_THREADS=2 VJ_Q4_MAX_ROWS=96
export VJ_Q4_MIX_UP=1 VJ_Q4_MIX_FOUR=1 VJ_Q4_MIX_BF_ROWS=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO="$K/vj_q4_attn.co"
export VJ_Q4_DRAFT_LOAD=1 VJ_Q4_DRAFT_TRIAL=1 VJ_Q4_MTP_TAILS=1 VJ_Q4_DRAFT_WARM=1 VJ_Q4_MTP_HEAD60=1 VJ_Q4_MTP_QUERY_PREFIX=1 VJ_Q4_VERIFY_WARM=1
unset VJ_Q4_DRAFT_FIT VJ_Q4_COPY_ONLY VJ_Q4_AR_INT8 VJ_Q4_AR_SHARED_CELLS VJ_Q4_DRAFT_BREADTH
[[ $(command -v gpuq) == */lanes/bin/gpuq && ! -e $O/card7.log ]]
grep -q '^PASS 00616fc5' build7.log
grep -q '^96 cap: .*PASS' plan7.log
[[ $(grep -c PASS churn7.log) == 9 ]]
grep -q '^FINISH' sim7.log
# A: K1. B/C take a K3 request but cap learned depth at one for >=16 chats.
A='env:VJ_Q4_DRAFT_BREADTH= 30:1 16:1'
B='env:VJ_Q4_DRAFT_BREADTH=1 30:3 16:3'
C='env:VJ_Q4_DRAFT_BREADTH=2 30:3 16:3'
P='env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1'
P="$P 30:0 16:0 $A $B $C $A $B $C $A $B $C 20:3 24:3 env:VJ_Q4_DRAFT_BREADTH= 20:1 24:1 30:0 16:0"
gpuq run --exclusive --wait 7200 --max-sec 420 --stop-on-disconnect --purpose qwen4-draft --desc 'Do fewer serial drafts and more chances for lagging chats improve the slowest chat at 16 to 30 users while preserving throughput and identical text?' -- bash -c 'gpuq verify || exit 1; exec nice -n19 "$@"' verify "$O/ab7" --kdir "$K" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --max-seq 8192 --cache-gb 1 --secs 6 --sustain 60 --slots 30 --ctx "$D/ctx2" --pin 1 --templog "$O/card7.temps" --plan "$P" >"$O/card7.log" 2>&1
grep -Eq '^EXACT: [1-9][0-9]* tokens compared .* 0 runs differ' "$O/card7.log"
[[ $(grep -c ^RESULT "$O/card7.log") == 26 ]]
echo 'PASS short K1/budget/fair'
