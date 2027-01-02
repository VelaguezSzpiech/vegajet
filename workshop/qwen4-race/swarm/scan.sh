#!/bin/bash
# Index scan shared by the three cards against the old one, in one load, 118K tokens per chat.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit; T=$D/log/scan1
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3 VJ_Q4_SCAN_SPLIT=47
mkdir -p $O/k7; cp $O/k6/*.co $O/k7/; cp $O/vj_q4_scan_new.co $O/k7/vj_q4_scan.co
$D/../lanes/bin/gpuq run --exclusive --wait 7200 --max-sec 1100 --stop-on-disconnect --purpose qwen4-scan-split --desc "Index scan of 30 chats with 118,000 tokens shared by all three cards, against two cards that both scan everything" -- $O/vj_q4_swarm18 --kdir $O/k7 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 122880 --cache-gb 1 --secs 6 --sustain 60 --slots 30 --ctx $D/ctx118 --pin 1 --templog $T.temps --plan "$ON env:VJ_Q4_SCAN_OFF=1 30:0 16:0 8:3 4:3 env:VJ_Q4_SCAN_OFF= 30:0 16:0 8:3 4:3 env:VJ_Q4_SCAN_MID=34 30:0 env:VJ_Q4_SCAN_MID=60 30:0" > $T.log 2>&1; echo "rc $?"
grep -E 'card .*free|PINNED|RESULT|STEP|EXACT|differs' $T.log | cut -c1-260; tail -n2 $T.log | cut -c1-250
