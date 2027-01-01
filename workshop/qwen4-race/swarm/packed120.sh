#!/bin/bash
# Compressed cache against fp16 on one text of 120K tokens. Two queue jobs: the cache is fixed at engine start.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k5 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
q() { gpuq run --exclusive --wait 7200 --max-sec 540 --stop-on-disconnect --purpose $1 --desc "$2" -- "${@:3}"; }
q qwen4-ref-120k "Reference predictions with the full attention cache on one text of 120,000 tokens" $O/vj_q4_quality2 $G --texts "$D/d120/0.txt:122880" --modes 0 --save $O/ref_120k.bin --templog $D/log/pl0.temps > $D/log/pl0.log 2>&1; echo "ref rc $?"
VJ_Q4_CACHE_PACKED=1 q qwen4-packed-120k "Does the compressed cache predict the same tokens as the full one on a text of 120,000 tokens" $O/vj_q4_quality2 $G --texts "$D/d120/0.txt:122880" --modes 0 --ref $O/ref_120k.bin --templog $D/log/pl1.temps > $D/log/pl1.log 2>&1; echo "packed rc $?"
grep -hE 'TEXT|QUALITY|TOTAL' $D/log/pl0.log $D/log/pl1.log; tail -qn1 $D/log/pl?.log | cut -c1-250
