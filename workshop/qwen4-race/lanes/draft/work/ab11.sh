#!/bin/bash
# Private K1 adaptation: shared ab.sh only times K0. Three orders.
set -euo pipefail
cd "$(dirname "$0")"
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round11
M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit; K=/srv/dev-bulk/builds/qwen4-swarm/attn/k7
export TMPDIR=${O%/round11}/tmp VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_HOST_THREADS=2 VJ_Q4_MAX_ROWS=96
export VJ_Q4_MIX_UP=1 VJ_Q4_MIX_FOUR=1 VJ_Q4_MIX_BF_ROWS=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_GTT_INPUTS=1 VJ_Q4_GDN_DEFER=1 VJ_Q4_GDN_FAST=1 VJ_Q4_GTT_VERIFY=1 VJ_Q4_BACK_BATCH=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO="$K/vj_q4_attn.co"
export VJ_Q4_DRAFT_LOAD=1 VJ_Q4_DRAFT_TRIAL=1 VJ_Q4_MTP_TAILS=1 VJ_Q4_DRAFT_WARM=1 VJ_Q4_MTP_HEAD60=1 VJ_Q4_MTP_QUERY_PREFIX=1 VJ_Q4_VERIFY_WARM=1 VJ_Q4_DRAFT_MID=2 VJ_Q4_DRAFT_CO="$K/vj_q4_draft.co" VJ_Q4_DRAFT_REPORT=1
unset VJ_Q4_DRAFT_FIT VJ_Q4_COPY_ONLY VJ_Q4_AR_INT8 VJ_Q4_AR_SHARED_CELLS VJ_Q4_DRAFT_FAIR16 VJ_Q4_DRAFT_BALANCE VJ_Q4_MTP_LIVE16
export VJ_Q4_MTP_IQ4=1 VJ_Q4_DRAFT_AHEAD=2
[[ $(command -v gpuq) == */lanes/bin/gpuq && ! -e $O/card11.log ]]
grep -q '^PASS 2ae4565f' build11.log
grep -q '^PASS 3 balance' control11.log
grep -q '^FINISH' sim11.log
grep -q '^FINISH' livesim11.log
grep -q '^PASS 3 balance' livecontrol11.log
[[ $(grep -c 'K/V PASS' prefix11.log) == 35 ]]
L='env:VJ_Q4_DRAFT_BALANCE= env:VJ_Q4_MTP_LIVE16=1 20:1 24:1 env:VJ_Q4_MTP_LIVE16='
G='env:VJ_Q4_DRAFT_BALANCE=30 env:VJ_Q4_MTP_LIVE16=1 20:1 24:1 env:VJ_Q4_MTP_LIVE16='
A='env:VJ_Q4_DRAFT_BALANCE= 20:1 16:1 24:1'
B='env:VJ_Q4_DRAFT_BALANCE=28 16:1'
C='env:VJ_Q4_DRAFT_BALANCE=29 16:1'
F='env:VJ_Q4_DRAFT_BALANCE=30 20:1 16:1 24:1'
P='env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1'
P="$P 24:0 20:0 16:0 $A $B $L $C $F $G $B $G $F $A $L $C $L $F $C $G $B $A 24:0 20:0 16:0"
gpuq run --exclusive --wait 7200 --max-sec 1100 --stop-on-disconnect --purpose qwen4-draft --desc 'Do shorter prepared checks at 16 chats and allocating draft rows by longer-term progress at 16, 20 and 24 raise average and slowest speed at 118000 tokens? Compare three widths and a 16-query draft step against current and plain text.' -- bash -c 'gpuq verify || exit 1; exec nice -n19 "$@"' verify "$O/ab11" --kdir "$K" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --max-seq 122880 --cache-gb 1 --secs 5 --sustain 60 --slots 24 --ctx "$D/ctx118" --pin 1 --templog "$O/card11.temps" --plan "$P" >"$O/card11.log" 2>&1
grep -Eq '^EXACT: [1-9][0-9]* tokens compared .* 0 runs differ' "$O/card11.log"
if grep -q 'differs at' "$O/card11.log";then exit 2;fi
[[ $(grep -c ^RESULT "$O/card11.log") == 42 ]]
echo 'PASS 118K K1 / AHEAD=2 vs balanced 28, 29, 30 and live16'
