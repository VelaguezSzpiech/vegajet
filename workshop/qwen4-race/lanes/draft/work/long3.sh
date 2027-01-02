#!/bin/bash
# Draft variant of lanes/ab.sh: K=0 bypasses BatchChats; need K=3 and net tokens/s.
# Retain the requested long screen; add the repeated A/B to that same load.
set -eu
cd "$(dirname "$0")"; W=$PWD
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
K=/srv/dev-bulk/builds/qwen4-swarm/attn/k7
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=1 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MAX_ROWS=96 TMPDIR=$W/tmp
export VJ_Q4_DRAFT_REPORT=1
unset VJ_Q4_AR_INT8 VJ_Q4_AR_SHARED_CELLS VJ_Q4_DRAFT_LOAD VJ_Q4_COPY_ONLY VJ_Q4_MTP_TAILS VJ_Q4_DRAFT_FIT VJ_Q4_DRAFT_TRIAL
[[ $(command -v gpuq) == */lanes/bin/gpuq ]] && grep -q '^PASS d2d44f06' build3.log || exit 1
grep -q '^PASS short$' short3.result
grep -q '^PASS d2d44f06 .*4b5d8bd4' abc-build.log
grep -q '^PASS profitable' guard.log
grep -q '^96 rows PASS' guardrows.log
grep -q '^96 rows PASS' rows3.log
grep -q '^64 -> 32 pending: .* PASS' thead.log
grep -q '^FINISH' tail-forecast.log
plan="$ON 16:0 20:0 24:0 30:0 env:VJ_Q4_DRAFT_LOAD=1 16:3 20:3 24:3 30:3 env:VJ_Q4_COPY_ONLY=1 30:3 env:VJ_Q4_COPY_ONLY= 30:0 16:0"
A='env:VJ_Q4_MTP_TAILS= 30:3 16:3'; B='env:VJ_Q4_MTP_TAILS=1 30:3 16:3'
plan="$plan env:VJ_Q4_DRAFT_TRIAL=1 $A $B $A $B env:VJ_Q4_DRAFT_TRIAL= env:VJ_Q4_DRAFT_FIT=1 30:3 16:3"
f=$W/long3
[[ ! -e $f.log ]] || exit 1
gpuq run --exclusive --wait 7200 --max-sec 1100 --stop-on-disconnect --purpose qwen4-draft --desc 'At 118000 tokens, check plain against adaptive drafts and copying for 16 to 30 chats; does skipping unused draft scores improve speed and preserve text?' -- nice -n19 "$O/ab3" --kdir "$K" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --max-seq 122880 --cache-gb 1 --secs 6 --sustain 60 --slots 30 --ctx "$D/ctx118" --pin 1 --templog "$f.temps" --plan "$plan" >"$f.log" 2>&1
grep -Eq '^EXACT: [1-9][0-9]* tokens compared .* 0 runs differ' "$f.log"
if grep -Eq 'AUDIT place|AUDIT history|[1-9][0-9]* odd|differs at' "$f.log"; then exit 2; fi
[[ $(grep -c ^RESULT "$f.log") == 21 ]]
echo 'PASS long' >"$f.result"
