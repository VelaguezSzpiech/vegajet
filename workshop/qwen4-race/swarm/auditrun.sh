#!/bin/bash
# The failing plan itself, every score of every step compared with the first time the same text was computed. Full cache.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_HOST_THREADS=3
gpuq run --exclusive --wait 7200 --max-sec 420 --stop-on-disconnect --purpose qwen4-audit --desc "Which step first gives a different score for the same text in real Qwen4 runs with drafts" -- $O/vj_q4_swarm14 --kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --max-seq 8192 --cache-gb 2 --secs 7 --sustain 60 --slots 30 --ctx $D/ctx2 --pincheck 600 --audit 1 --templog $D/log/au.temps --plan "$ON 4:3 4:3 4:3 4:3 4:3 4:3 30:0 8:3" > $D/log/au.log 2>&1
echo "rc $?"; grep -A2 -E 'AUDIT|differs|EXACT|DIRECT' $D/log/au.log | grep -vE '^--|RESULT' | cut -c1-260 | head -90; tail -n1 $D/log/au.log | cut -c1-250
