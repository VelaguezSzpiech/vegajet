#!/bin/bash
# chk.sh small|real BUILD: cached prompts against the same prompts without the cache, byte for byte
cd /srv/dev-bulk/builds/m5n/promptcache/work
if [ $1 = small ]; then a="--gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6"; else a="--gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)"; fi
if [ $1 = small ]; then cp chk.jsonl chk_small.jsonl; else grep '"mtp/' chk.jsonl > chk_real.jsonl; fi
timeout 280 ./$2/vj_m5n_engine $a --devices 0,1,2 --chunk 32 --shortlist 262144 --fast-m --draft-screen --prompt-cache ${CACHE:-6144} --cache-check --prompts chk_$1.jsonl > chk_$1.log 2> chk_$1.err
rc=$?; echo rc=$rc; grep cache-check chk_$1.log | cut -c1-200; tail -3 chk_$1.err
[ $rc = 0 ] || exit 1
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python3 - $1 "${CACHE:-}" <<'P' || exit 1
import sys; from results import *
k,cache=sys.argv[1:]; Q=jobs(f'chk_{k}.jsonl'); R=load(f'chk_{k}.log',[q['id'] for q in Q])
got(f'got_chk_{k}{"_tight" if cache else ""}.jsonl',Q,R)
hits=sum(d['cached_tokens']>0 for d in R.values()); print('cache hits',hits,'of',len(Q)); sys.exit(hits<1 if cache else hits*14<11*len(Q))
P
[ $1 = small ] && [ -z "${CACHE:-}" ] || exit 0
timeout 100 ./$2/vj_m5n_engine $a --devices 0,1,2 --chunk 32 --lanes 4 --spec mtp --prompt-cache 6144 --prompts lanes.jsonl > lanes_$1.log 2> lanes_$1.err; r=$?; echo lanes rc=$r; [ $r = 0 ] || exit 1
PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 python3 - $1 <<'P'
import sys; from results import *
k=sys.argv[1]; Q=jobs('lanes.jsonl'); R=load(f'lanes_{k}.log',[q['id'] for q in Q]); got(f'got_lanes_{k}.jsonl',Q,R)
cold=sum(d['cached_tokens'] for i,d in R.items() if i.endswith('/0')); hot=sum(d['cached_tokens'] for i,d in R.items() if i.endswith('/1'))
print(len(R),'results; cached tokens',hot,'; of cold requests',cold); sys.exit(bool(cold or not hot))
P
