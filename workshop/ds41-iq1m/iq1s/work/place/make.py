# S placement from recorded M routes (fit counts), checked on held-out routes. usage: make.py HOT_BYTES_PER_CARD OUT
import sys,json,collections
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/iq1s/src/tools')
from ram_replay import sizes
R='/srv/dev/projects/ds41-iq1m/main/work/t26/split26/'
sz=sizes('/srv/dev/projects/ds41-iq1m/meta/iq1s_allocation.txt'); cap=3*int(float(sys.argv[1]))
cnt=collections.Counter()
for d in('fit-code','fit-prose'):
    for l in open(R+d+'/counts'): a,b,c=map(int,l.split()); cnt[a,b]+=c
def greedy(keys,room):
    hot=set()
    for k in sorted(keys,key=lambda k:(-cnt[k],k)):
        if sz[k[0]]<=room: hot.add(k); room-=sz[k[0]]
    return hot
allk=[(l,e) for l in range(40) for e in range(384)]
n=int(cap/sum(sz)); plans={'uniform':set().union(*(greedy([(l,e) for e in range(384)],n*sz[l]) for l in range(40))),'global':greedy(allk,cap)}
for name,hot in plans.items():
    per=[sum((l,e) in hot for e in range(384)) for l in range(40)]
    print(name,len(hot),f'{len(hot)/153.6:.1f}% per layer {min(per)}..{max(per)} GB {sum(sz[l] for l,_ in hot)/1e9:.2f}')
    for t in('test-code','test-prose'):
        rt=json.load(open(R+t+'/after.json'))['routes']; miss=b=tot=0
        for tok in rt:
            for l,row in enumerate(tok):
                for e in row:
                    tot+=1
                    if (l,e) not in hot: miss+=1; b+=sz[l]
        print('  ',t,f'outside cards {100*miss/tot:.2f}%  {b/len(rt)/1e6:.1f} MB per token')
hot=plans['global']
with open(sys.argv[2],'w') as f:
    for l,e in allk: print(l,e,sz[l],int((l,e) in hot),file=f)
