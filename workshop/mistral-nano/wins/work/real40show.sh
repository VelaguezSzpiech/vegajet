cd /srv/dev-bulk/builds/m5n/wins/work; V=$1; python3 - $V <<'P'
import json,sys
v=sys.argv[1]; ref={}
for l in open('real_v5.log'):
    if 'VJ_M5N' in l: j=json.loads(l[l.index('{'):]); ref[j['id']]=j
for l in open(f'real_{v}.log'):
    if 'VJ_M5N' in l:
        j=json.loads(l[l.index('{'):]); n=len(j['ids'])-1; a,b=j['ids'],ref[j['id']]['ids']
        same=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        print(j['id'],n+1,'tok',round(j['decode_ms']/n,3),'ms',round(1e3*n/j['decode_ms'],1),'tok/s; same as v5 for',same,'of',len(b))
    elif 'engine:' in l: print(l.strip())
P
grep '^path rank 1' realprof_$V.log; grep '^step' real40_$V.log
python3 ../src/tools/m5n/m5n_oracle.py cmp --ref par40/ref --got real40_$V --min-cos 0.998 > cmp40_$V.txt; tail -3 cmp40_$V.txt
