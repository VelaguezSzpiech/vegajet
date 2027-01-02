#!/bin/bash
# bf-dump.sh STACK   raw arguments of the launches that bf-diff.py names, before and after
O=/srv/dev-bulk/builds/hy41/draft2/bf; cd /srv/dev/projects/hy41-flash/draft2/work; H=../../heavy.sh
if [ ! -x $O/before2/replay ]; then mkdir -p $O/before2 $O/after2; export TMPDIR=$O/tmp
(cd /srv/dev-bulk/builds/hy41/draft2/w6; /srv/dev/projects/hy41-flash/heavy.sh timeout 600 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I/srv/dev-bulk/builds/hy41/decode3/climb8/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/kfd2.o) || exit 1
for w in before after; do g++ $O/$w/{hy41_engine,gguf_reader}.o $O/kfd2.o -lpthread -ldl -o $O/${w}2/replay || exit 1; done; fi
python3 bf-diff.py $1 full > bf-diff-$1.log || exit 1; L=$(python3 - $1 <<'P'
import re,sys
print(','.join(sorted({x for l in open(f'bf-diff-{sys.argv[1]}.log') for x in re.findall(r'\d+',l.split('IDX')[1])},key=int)))
P
)
LA=$(python3 -c "print(','.join(str(int(x)-1) for x in '$L'.split(',') if int(x)>200))")
LAUNCH_DUMP=$L $H bash bf-replay.sh before2 $1 | grep -a '^DUMP\|^rc' > bf-dump-$1-before.log; LAUNCH_DUMP=$LA $H bash bf-replay.sh after2 $1 | grep -a '^DUMP\|^rc' > bf-dump-$1-after.log
python3 - $1 <<'P'
import sys,re
s=sys.argv[1]; R=lambda w:{(l.split()[2],int(l.split()[4])):l.split() for l in open(f'bf-dump-{s}-{w}.log') if l.startswith('DUMP')}
a,b=R('before'),R('after'); kinds={}; bad=0; n=0
for (c,i),x in a.items():
    if i<200: print('only before:',' '.join(x)); continue
    y=b[(c,i-1)]; assert x[5:8]==y[5:8]; 
    for k,(p,q) in enumerate(zip(x[8:],y[8:])):
        rp,np=re.split('[=~]',p); rq,nq=re.split('[=~]',q)
        if np==nq: continue
        n+=1; kinds.setdefault((x[5],k*8,'raw equal' if rp==rq else 'RAW DIFFERENT'),[]).append(rp); bad+=rp!=rq
assert len(a) and len(a)==len(b)+3, (len(a),len(b))
for k,v in kinds.items(): print(k,len(v),sorted(set(v))[:6])
print('words that differ after renumbering',n,'of them raw different',bad)
P
