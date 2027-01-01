#!/bin/bash
set -eu
cd "$(dirname "$0")"; W=$PWD
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
K=/srv/dev-bulk/builds/qwen4-swarm/attn/k7
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=1 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MAX_ROWS=96 TMPDIR=$W/tmp
unset VJ_Q4_AR_INT8 VJ_Q4_AR_SHARED_CELLS VJ_Q4_DRAFT_LOAD VJ_Q4_COPY_ONLY
[[ $(command -v gpuq) == */lanes/bin/gpuq ]] && grep -q '^PASS d2d44f06' build3.log || exit 1
case $1 in
 short) ctx=ctx2; max=8192; opts=(--audit 1); timer=540; secs=5
 plan="$ON 16:0 30:0 16:3 30:3 env:VJ_Q4_DRAFT_LOAD=1 16:3 30:3 env:VJ_Q4_COPY_ONLY=1 30:3"
 desc='Check identical scores and tokens for 16 and 30 chats with larger batches, adaptive drafts and copying versus plain decoding';;
 long) grep -q '^PASS short$' short3.result || exit 1
 ctx=ctx118; max=122880; opts=(); timer=1100; secs=6
 plan="$ON 16:0 20:0 24:0 30:0 env:VJ_Q4_DRAFT_LOAD=1 16:3 20:3 24:3 30:3 env:VJ_Q4_COPY_ONLY=1 30:3 env:VJ_Q4_COPY_ONLY= 30:0 16:0"
 desc='Does choosing proposals by load beat plain decoding at 16 to 30 chats with 118000 tokens each, including the slowest chat?';;
 *) exit 1;;
esac
f=$W/${1}3
[[ ! -e $f.log ]] || exit 1
gpuq run --exclusive --wait 7200 --max-sec "$timer" --stop-on-disconnect --purpose qwen4-draft --desc "$desc" -- nice -n19 "$O/screen3" --kdir "$K" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --max-seq "$max" --cache-gb 1 --secs "$secs" --sustain 60 --slots 30 --ctx "$D/$ctx" --pin 1 --templog "$f.temps" "${opts[@]}" --plan "$plan" >"$f.log" 2>&1
grep -Eq '^EXACT: [1-9][0-9]* tokens compared .* 0 runs differ' "$f.log"
if grep -Eq 'AUDIT place|AUDIT history|[1-9][0-9]* odd|differs at' "$f.log"; then exit 2; fi
if [[ $1 == short ]]; then
 grep -q 'AUDIT so far: .* 0 odd' "$f.log"
 awk -F'rows ' '/^RESULT/ && $2+0>32 {ok=1} END{exit !ok}' "$f.log"
fi
echo "PASS $1" >"$f.result"
