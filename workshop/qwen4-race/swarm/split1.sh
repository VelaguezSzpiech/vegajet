#!/bin/bash
# Attention cache on two cards (VJ_Q4_KV_SPLIT): quality, speed with 30 x 8K, then 30 x 120K reserved.
D=/srv/dev/projects/qwen4-race/swarm; O=/srv/dev-bulk/builds/qwen4-swarm/attn; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
G="--kdir $O/k6 --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
T="$D/ctx/1.txt:16384 $D/ctx/5.txt:8192 $D/ctx/4.txt:8192 $D/ctx/2.txt:4096"
ON="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1
q() { gpuq run --exclusive --wait 7200 --max-sec $1 --stop-on-disconnect --purpose $2 --desc "$3" -- "${@:4}"; }
q 300 qwen4-split-text "Attention cache divided over two cards: same predictions as the full cache on 37,000 tokens of text" $O/vj_q4_quality6 $G --texts "$T" --modes 0 --ref $O/ref_short.bin --templog $D/log/sq.temps > $D/log/sq.log 2>&1; r=$?; echo "quality rc $r"
grep -hE 'QUALITY|TOTAL' $D/log/sq.log; [ $r = 0 ] || { tail -3 $D/log/sq.log | cut -c1-300; exit 1; }
export VJ_Q4_HOST_THREADS=3
q 240 qwen4-split-speed "Whole Qwen4 step with the attention cache on two cards, 1 to 30 chats" $O/vj_q4_swarm6 $G --max-seq 8192 --cache-gb 4 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx2 --templog $D/log/ss.temps --plan "$ON 30:0 30:0 16:0 8:3 8:3 4:3 1:3 30:0prof" > $D/log/ss.log 2>&1; echo "speed rc $?"
q 180 qwen4-split-30x120k "Do 30 chats with room for 120,000 tokens each fit into the cards" $O/vj_q4_swarm6 $G --max-seq 122880 --cache-gb 2 --secs 5 --sustain 60 --slots 30 --ctx $D/ctx2 --templog $D/log/sf.temps --plan "$ON 30:0 8:3" > $D/log/sf.log 2>&1; echo "fit rc $?"
for f in ss sf; do echo "== $f"; grep -E 'weights card|card .*free|PREFILL|RESULT|STEP|EXACT|differs' $D/log/$f.log | cut -c1-250; tail -n1 $D/log/$f.log | cut -c1-250; done
python3 - <<'P'
import re
cur=None
for l in open('/srv/dev/projects/qwen4-race/swarm/log/ss.log'):
    if l.startswith('--- card 0'): cur={}
    m=re.match(r'^([012]) (\d+)\s+([\d.]+) us  (\S+) .*n=(\d+)',l)
    if m and cur is not None: cur.setdefault(m[4],[0,0,0])[int(m[1])]=round(float(m[3]))
for k,v in sorted((cur or {}).items(),key=lambda x:-max(x[1]))[:26]: print(f'{k:36s}',v)
P
