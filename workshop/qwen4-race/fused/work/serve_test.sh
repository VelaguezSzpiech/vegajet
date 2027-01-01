#!/bin/bash
# serve_test.sh BUILD: the same conversation with everything on, then without drafts and cache; the texts must be equal
cd /srv/dev/projects/qwen4-race/fused; B=$PWD/$1; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; mkdir -p work/serve
run() { n=$1; shift; echo "== $n"; ../gq3.sh fused-serve 170 bash -c '"$0" "${@:3}" > "$1" 2>&1 & p=$!; timeout 140 python3 work/chat_client.py 8097 "$2"; rc=$?; kill -INT $p; wait $p; echo "client $rc, server $?"' \
  $B/vj_q4_serve work/serve/$n.log work/serve/$n.json --kdir $B --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --port 8097 --max-seq 16384 "$@"; grep -E "^prompt|^cache|die|rror" work/serve/$n.log | cut -c1-190; }
run all; run plain --drafts 0 --lookup 0 --cache-gb 0
python3 - <<'P'
import json
a,b=(json.load(open(f'work/serve/{n}.json')) for n in ('all','plain'))
for i,(x,y) in enumerate(zip(a,b)): print('answer',i+1,'EQUAL' if x==y else 'DIFFERENT')
P
