#!/bin/bash
# Bits must not depend on the rows per step: fp16 cache, compressed cache, compressed and split.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
export VJ_Q4_SHARED_ATTN=8 VJ_Q4_WIDE_SELECT=1 VJ_Q4_DENSE_ROWS=1 VJ_Q4_HC_ROWS=1 VJ_Q4_AR_PACKED=1 VJ_Q4_HEAD16=1
for c in split packed full; do
  unset VJ_Q4_CACHE_PACKED VJ_Q4_KV_SPLIT; [ $c = full ] || export VJ_Q4_CACHE_PACKED=1; [ $c = split ] && export VJ_Q4_KV_SPLIT=1
  gpuq run --exclusive --wait 7200 --max-sec 540 --stop-on-disconnect --purpose qwen4-shapes-$c --desc "One Qwen4 chat wrote a different token: are the scores bit-equal for every number of rows per step ($c cache)" -- $O/vj_q4_shapes $G --texts "$D/d120/0.txt:3200" --shapes "32 32 9 16 v2 v4 v6 v8 1 1" --templog $D/log/sh_$c.temps > $D/log/sh_$c.log 2>&1
  echo "== $c rc $?"; grep SHAPE $D/log/sh_$c.log || tail -n2 $D/log/sh_$c.log | cut -c1-250
done
