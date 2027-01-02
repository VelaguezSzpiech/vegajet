#!/bin/bash
# chk.sh small|real BUILD: cached prompts against the same prompts without the cache, byte for byte
cd /srv/dev-bulk/builds/m5n/release/work/audit12/promptcache/work
if [ $1 = small ]; then a="--gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6"; else a="--gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)"; fi
if [ $1 = small ]; then cp chk.jsonl chk_small.jsonl; else grep '"mtp/' chk.jsonl > chk_real.jsonl; fi
timeout 280 ./$2/vj_m5n_engine $a --devices 0,1,2 --chunk 32 --shortlist 262144 --fast-m --draft-screen --prompt-cache ${CACHE:-6144} --cache-check --prompts chk_$1.jsonl > chk_$1.log 2> chk_$1.err
rc=$?; echo rc=$rc; grep cache-check chk_$1.log | cut -c1-200; tail -3 chk_$1.err
[ $rc = 0 ] || exit 1
python3 - $1 "${CACHE:-}" <<'P' || exit 1
import json,sys
R=[json.loads(l.split(' ',1)[1]) for l in open(f'chk_{sys.argv[1]}.log') if l.startswith('VJ_M5N_RESULT')]
want=[json.loads(l) for l in open(f'chk_{sys.argv[1]}.jsonl')]
hits=sum(d['cached_tokens']>0 for d in R); out=open(f'got_chk_{sys.argv[1]}.jsonl','w'); by={d['id']:d for d in R}
for q in want: out.write(json.dumps({'id':q['id'],'ids':q['ids'],'max_new':q['max_new'],'eos':None,'got':by.get(q['id'],{}).get('ids')})+'\n')
print('cache hits',hits,'of',len(want)); sys.exit(len(R)!=len(want) or sys.argv[2]=='' and hits*14<11*len(want))
P
[ $1 = small ] && [ -z "${CACHE:-}" ] || exit 0
timeout 100 ./$2/vj_m5n_engine $a --devices 0,1,2 --chunk 32 --lanes 4 --spec mtp --prompt-cache 6144 --prompts lanes.jsonl > lanes_$1.log 2> lanes_$1.err; r=$?; echo lanes rc=$r; [ $r = 0 ] || exit 1
python3 - $1 <<'P'
import json,sys
R={}
for l in open(f'lanes_{sys.argv[1]}.log'):
    if l.startswith('VJ_M5N_RESULT'):
        d=json.loads(l.split(' ',1)[1]); R[d['id']]=d
bad=[k for k in R if k.endswith('/1') and R[k]['ids']!=R[k[:-1]+'0']['ids']]
out=open(f'got_lanes_{sys.argv[1]}.jsonl','w')
for l in open('lanes.jsonl'):
    q=json.loads(l); out.write(json.dumps({'id':q['id'],'ids':q['ids'],'max_new':q['max_new'],'eos':None,'got':R.get(q['id'],{}).get('ids')})+'\n')
any(d['cached_tokens'] for k,d in R.items() if k.endswith('/0')) and sys.exit('lanes: a cold request used the cache')
bad and sys.exit("lanes FAIL"); len(R)==22 or sys.exit("lanes: results missing"); sum(d["cached_tokens"] for d in R.values()) or sys.exit("lanes: no cache hit")
print(len(R),'of 22 results; cached differs from cold:',bad or 'none','| cached tokens:',sum(d['cached_tokens'] for d in R.values()),'| cold ones cached:',sum(d['cached_tokens'] for k,d in R.items() if k.endswith('/0')))
P
