#!/bin/bash
# many_serve.sh KERNELDIR SERVERDIR CHATS: several chats at once with the server
cd /srv/dev/projects/qwen4-race/fused; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; L=work/serve/many.log
../gq3.sh fused-serve-many 170 bash -c '"$0" "${@:2}" > "$1" 2>&1 & p=$!; timeout 140 python3 work/${CLIENT:-many_client.py} 8097; rc=$?; kill -INT $p; wait $p; echo "client $rc, server $?"' \
  $PWD/$2/vj_q4_serve $L --kdir $PWD/$1 --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --port 8097 --max-seq 16384 --chats $3 --effort ${EFFORT:-off}
grep -E "^prompt|die|rror" $L | cut -c1-200
