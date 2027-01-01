#!/bin/bash
# Compressed cache against fp16: quality on 37K tokens of text, then speed. Four separate queue jobs, because the cache is fixed at engine start.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k5 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
T="$D/ctx/1.txt:16384 $D/ctx/5.txt:8192 $D/ctx/4.txt:8192 $D/ctx/2.txt:4096"
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
q() { gpuq run --exclusive --wait 7200 --max-sec $1 --stop-on-disconnect --purpose $2 --desc "$3" -- "${@:4}"; }
q 300 qwen4-ref-text "Reference predictions with the full attention cache, 37,000 tokens of text" $O/vj_q4_quality2 $G --texts "$T" --modes 0 --save $O/ref_short.bin --templog $D/log/pq0.temps > $D/log/pq0.log 2>&1; echo "ref rc $?"
VJ_Q4_CACHE_PACKED=1 q 300 qwen4-packed-text "Does the real compressed cache predict the same tokens as the full one, 37,000 tokens of text" $O/vj_q4_quality2 $G --texts "$T" --modes 0 --ref $O/ref_short.bin --templog $D/log/pq1.temps > $D/log/pq1.log 2>&1; echo "packed rc $?"
for p in 1 0; do
  if [ $p = 1 ]; then export VJ_Q4_CACHE_PACKED=1; else unset VJ_Q4_CACHE_PACKED; fi
  VJ_Q4_HOST_THREADS=3 q 240 qwen4-packed-speed$p "Whole Qwen4 step with the $([ $p = 1 ] && echo compressed || echo full) attention cache, 4 to 30 chats" $O/vj_q4_swarm5 $G --max-seq 8192 --cache-gb 4 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx2 --templog $D/log/ps$p.temps --plan "$ON 30:0 30:0 16:0 8:3 8:3 4:3 1:3 30:0prof" > $D/log/ps$p.log 2>&1; echo "speed packed=$p rc $?"
done
grep -hE 'TEXT|QUALITY|TOTAL' $D/log/pq1.log
for p in 1 0; do echo "== packed=$p"; grep -E 'weights card|card .*free|cache places|PREFILL|RESULT|STEP|EXACT|differs' $D/log/ps$p.log | cut -c1-250; grep -E '^0 30 .*(attn|packed|shared|qsa|prep|pool)' $D/log/ps$p.log; done
tail -qn1 $D/log/pq?.log $D/log/ps?.log | cut -c1-250
