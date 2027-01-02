# trace5.py   every expert launch of trace64a: form, tiles, groups, us (mean of three cards, stamp cost taken off)
import re,sys,collections
import numpy as np
sys.path.insert(0,'../trace')
X='/srv/dev-bulk/builds/hy41/decode3/engine_trace1/dump-trace64a/trace.txt'
E={};T=collections.defaultdict(list);P=collections.defaultdict(float);n=collections.Counter();B={}
for l in open(X):
    q=l.split()
    if l[0]=='E': E[int(q[1]),int(q[2])]=np.bincount(np.array(q[3:],int),minlength=512)
    elif l[0]=='B': B[int(q[1]),int(q[2])]=float(q[4])
    elif l[0]=='L':
        n[int(q[1]),int(q[2])]+=1; k=q[8].split('|')[0]; m=re.match(r'vj_hy41_pre_(up|down)_(\w+?)_v(\d)_t(\d)$',k)
        if m: T[int(q[1]),int(q[5]),m[1],m[2],int(m[4])].append((int(q[2]),int(q[4]),(int(q[7])-int(q[6]))/25.))
def tiles(c): r=c%8; return {8:int((c//8).sum()+(r>4).sum()),4:int(((r>2)&(r<5)).sum()),2:int((r==2).sum()),1:int((r==1).sum())}
GF={}
for (p,l,d,f,t) in T: GF.setdefault((l,d),set()).add(f)
R=[]
for (p,l,d,f,t),v in T.items():
    s=(B[1,p]-(B[0,p]+B[2,p])/2)/max(n[p,c] for c in range(3)); nt=tiles(E[p,l])[t]; per=6 if d=='down' else 2 if len(GF[l,d])==2 else 4
    assert len(v)==3; R.append((p,l,d,f,t,nt,nt*per,np.mean([x[2] for x in v])-s,np.ptp([x[2] for x in v])))
if __name__=='__main__':
    print(len(R),'launches, spread of the cards median %.1f us'%np.median([r[8] for r in R]),'total us a token %.1f'%(sum(r[7] for r in R)/768))
    for d,f in (('up','iq4xs'),('up','iq3s'),('up','iq2s'),('down','iq4xs'),('down','iq3s')):
        for t in (8,4,2,1):
            b=collections.defaultdict(list)
            for r in R:
                if r[2]==d and r[3]==f and r[4]==t: b[r[6]//60].append(r[7])
            print(d,f,t,'groups/60: us (count)',' '.join(f'{k}:{np.median(v):.0f}({len(v)})' for k,v in sorted(b.items())))
