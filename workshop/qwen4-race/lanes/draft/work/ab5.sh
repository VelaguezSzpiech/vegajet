#!/bin/bash
# Private K3 adaptation of lanes/ab.sh: K0 never runs MTP and raw step time
# doesn't measure tokens when the number of proposals varies. One model load.
set -euo pipefail
cd "$(dirname "$0")"
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round5
M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit; K=/srv/dev-bulk/builds/qwen4-swarm/attn/k7
export TMPDIR=${O%/round5}/tmp VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_HOST_THREADS=1 VJ_Q4_MAX_ROWS=96
export VJ_Q4_MIX_HEAD=1 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO="$K/vj_q4_attn.co"
export VJ_Q4_DRAFT_LOAD=1 VJ_Q4_DRAFT_TRIAL=1 VJ_Q4_MTP_TAILS=1
unset VJ_Q4_DRAFT_FIT VJ_Q4_COPY_ONLY VJ_Q4_AR_INT8 VJ_Q4_AR_SPLIT VJ_Q4_AR_SHARED_CELLS VJ_Q4_MTP_HEAD60 VJ_Q4_MTP_QUERY_PREFIX VJ_Q4_DRAFT_WARM
[[ $(command -v gpuq) == */lanes/bin/gpuq && ! -e $O/card5.log ]]
grep -q '^PASS 308905ab' build5.log
grep -q '^96: .*PASS' head5-emu.log
grep -q '^96 refresh.*PASS' query5-emu.log
grep -q '^FINISH' sim5.log
grep -q '^32 chats .*PASS' warm5.log
A='env:VJ_Q4_MTP_HEAD60= env:VJ_Q4_MTP_QUERY_PREFIX= env:VJ_Q4_DRAFT_WARM='
B='env:VJ_Q4_MTP_HEAD60=1 env:VJ_Q4_MTP_QUERY_PREFIX='
C='env:VJ_Q4_MTP_HEAD60=1 env:VJ_Q4_MTP_QUERY_PREFIX=1'
P='env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1'
W='env:VJ_Q4_DRAFT_WARM=1'
P="$P 30:0 16:0 $A 30:3 16:3 $B 30:3 16:3 $C 30:3 16:3 $W 30:3 16:3 $A 30:3 16:3 $B 30:3 16:3 $C 30:3 16:3 $W 30:3 16:3 $A 30:3trace $C $W 30:3trace"
gpuq run --exclusive --wait 7200 --max-sec 420 --stop-on-disconnect --purpose qwen4-draft --desc 'Do balanced proposal scores, fewer unused queries and skipping late file hints speed up 30 and 16 chats with identical text?' -- bash -c 'gpuq verify || exit 1; exec nice -n19 "$@"' verify "$O/ab5" --kdir "$K" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --max-seq 8192 --cache-gb 1 --secs 6 --sustain 60 --slots 30 --ctx "$D/ctx2" --pin 1 --templog "$O/card5.temps" --plan "$P" >"$O/card5.log" 2>&1
grep -Eq '^EXACT: [1-9][0-9]* tokens compared .* 0 runs differ' "$O/card5.log"
[[ $(grep -c ^RESULT "$O/card5.log") == 20 ]]
echo 'PASS short K3 repeated A/B/C/W'
