#!/bin/bash
# Long path from swarm/{real120,mri}.sh. Baseline prefill. Both formats
# provisioned on startup. A/B/B/A same prompts. The extra rounding can
# give benchmark rc=1 (cross-format token differences); preserve that rc.
set -eu
D=/srv/dev/projects/qwen4-race/swarm
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg
M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
W=/srv/dev/projects/qwen4-race/lanes/xchg/work
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=2 VJ_Q4_AR_SPLIT=0
export VJ_Q4_SHARED_ATTN=8 VJ_Q4_WIDE_SELECT=1 VJ_Q4_DENSE_ROWS=1 VJ_Q4_HC_ROWS=1 VJ_Q4_AR_PACKED=1 VJ_Q4_HEAD16=1
unset VJ_Q4_AR_INT8 VJ_Q4_AR_SHARED_CELLS
for f in /srv/dev-bulk/builds/qwen4-swarm/attn/k6/*.co; do ln -sf "$f" "$O/${f##*/}"; done
plan='30:0 16:0 30:0prof 16:0prof env:VJ_Q4_AR_SPLIT=1 30:0 16:0 30:0prof 16:0prof 16:0 30:0 env:VJ_Q4_AR_SPLIT=0 16:0 30:0'
gpuq run --exclusive --wait 7200 --max-sec 1100 --stop-on-disconnect --purpose qwen4-xchg --desc 'Does halving traffic on the slowest card link make 30 and 16 chats faster at 118000 tokens, despite the extra hop and rounding?' -- nice -n 19 taskset -c 6-8 "$O/vj_q4_swarm" --kdir "$O" --gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf" --ple-gguf "$M/Qwen4-35B-A3B-engram-Q8_0.gguf_file" --max-seq 122880 --cache-gb 1 --secs 6 --sustain 60 --slots 30 --ctx "$D/ctx118" --pin 1 --templog "$W/split.temps" --plan "$plan" >"$W/split-card.log" 2>&1
