#!/bin/bash
# Trace of whole steps by layer, for the export: 2,480 and 118,000 tokens a chat; plain steps, draft rounds, reading.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
P="30:0prof 20:0prof 16:0prof 8:0prof 4:0prof 1:0prof 8:3 8:3trace 6:3 6:3trace 4:3 4:3trace"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3
q() { gpuq run --exclusive --wait 7200 --max-sec $1 --stop-on-disconnect --purpose $2 --desc "$3" -- "${@:4}"; }
q 480 qwen4-mri-short "Where every microsecond goes with 1 to 30 parallel Qwen4 chats, 2,500 tokens each, for the export" $O/vj_q4_swarm16 $G --max-seq 8192 --cache-gb 1 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx2 --templog $D/log/mri_short.temps --plan "$ON 0:0@5read $P 30:0 16:0" > $D/log/mri_short.log 2>&1; r=$?; echo "short rc $r"; tail -n2 $D/log/mri_short.log | cut -c1-250; [ $r = 0 ] || exit 1
q 1000 qwen4-mri-long "The same with 118,000 tokens each" $O/vj_q4_swarm16 $G --max-seq 122880 --cache-gb 1 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx118 --pin 1 --templog $D/log/mri_long.temps --plan "$ON $P 30:0 16:0" > $D/log/mri_long.log 2>&1; echo "long rc $?"; tail -n2 $D/log/mri_long.log | cut -c1-250
grep -hE '^(READ|STEP|ROUND|RESULT|EXACT)' $D/log/mri_short.log $D/log/mri_long.log | cut -c1-200; grep -c '^MRI' $D/log/mri_short.log $D/log/mri_long.log
