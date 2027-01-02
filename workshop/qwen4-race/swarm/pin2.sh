#!/bin/bash
# 30 chats with 118K tokens each. First the pinned start against chats that read everything themselves (7K), then the real thing.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3
q() { gpuq run --exclusive --wait 7200 --max-sec $1 --stop-on-disconnect --purpose $2 --desc "$3" -- "${@:4}"; }
q 420 qwen4-pin-check2 "Chats that copy a shared start of 7,000 tokens must write the same text as chats that read it themselves" $O/vj_q4_swarm11 $G --max-seq 8192 --cache-gb 1 --secs 4 --sustain 60 --slots 30 --ctx $D/ctx7 --pincheck 200 --pin 1 --templog $D/log/pc2.temps --plan "$ON 3:0 8:3 30:0" > $D/log/pc2.log 2>&1; r=$?; echo "pin check rc $r"
grep -E 'PINNED|DIRECT|PREFILL|RESULT|EXACT|differs|WATCHDOG|copies open|copy card' $D/log/pc2.log | cut -c1-250; [ $r = 0 ] || { tail -3 $D/log/pc2.log | cut -c1-300; exit 1; }
