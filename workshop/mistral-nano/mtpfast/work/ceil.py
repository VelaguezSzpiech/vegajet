import json
T={1:4.84,2:6.07,3:6.88,4:7.58}; D=.36
R={}
for l in open('real.log'):
    if l.startswith('VJ_M5N_RESULT'):
        d=json.loads(l.split(' ',1)[1]); R[d['id']]=d
S=[]
for i,d in R.items():
    if not i.endswith('/fast-k3') or i.startswith('warm'): continue
    p=i[:-8]; raw=R[p+'/raw']; r=1000*(len(raw['ids'])-1)/raw['decode_ms']
    a=[h/max(1,t) for h,t in zip(d['hit'],d['tried'])]
    q=[1-a[0],a[0]*(1-a[1]),a[0]*a[1]*(1-a[2]),a[0]*a[1]*a[2]]
    tok=sum(q[k]*(k+1) for k in range(4)); A=sum(q[k]*T[k+1] for k in range(4)); B=A+sum(q[k]*min(3,k+1) for k in range(4))*D
    g=R[p+'/fast-gated']; gg=1000*(len(g['ids'])-1)/g['decode_ms']/r
    S.append((gg,tok*1000/A/r,tok*1000/B/r)); print(p,'accept',[round(x,2) for x in a],'gated x%.2f  free drafts+foresight x%.2f  real draft cost+foresight x%.2f'%S[-1])
print('mean',['%.2f'%(sum(x)/len(S)) for x in zip(*S)])
