"""Replays the traced prompt with the products of a card in several hardware queues (lanes). python3 lanes.py joint23.tsv
Fluid model of one card: a launch has work w (card-ms) and a drain a: its share is min(1,sqrt(w/a)) at the end, so alone it lasts w+a,
the law T=a+bn fitted by clprefill (launch-ends.log). Narrow launches (never fill the card) keep the constant share w/T.
Lanes share the card; what one cannot use the other gets. Base = today's order through the same model, checked against the trace."""
import sys,re,math
from collections import defaultdict
FIX={}
for l in open('/srv/dev/projects/ds41-iq1m/clprefill/work/scr/launch-ends.log'):
    m=re.match(r'(\S+)\s+gx\s+(\d+).*T =\s+(-?[\d.]+)',l)
    if m: FIX[m[1],int(m[2])]=max(0,float(m[3]))
P=defaultdict(list);C={};M=defaultdict(list)
for l in open(sys.argv[1]):
    t,s,r,*a=l.split()
    if t=='P': P[int(s),int(r)].append(None if a[1]=='BARRIER' else (a[1].replace('vj_ds41_tile_','').replace('@vram',''),int(a[2]),int(a[3]),0,int(a[7]),int(a[8])))
    elif t=='C': C[int(s),int(r)]=tuple(map(int,a))
    elif t=='M': M[int(s)].append((a[0],int(a[1])))
def batches(s,r):
    g0,h0,g1,h1=C[s,r];k=(h1-h0)/(g1-g0)/1e3;out=[[]]
    for x in P[s,r]:
        if x is None: out.append([]);continue
        n,gx,gy,_,b,e=x;out[-1].append((n,gx,gy,(e-b)*k,h0/1e3+(b-g0)*k,h0/1e3+(e-g0)*k))
    return [b for b in out if b]
def prof(x):
    n,gx,_,T=x[:4];a=FIX.get((n,gx),0.);a=min(a,T*.95)
    if a>.6*T: return (max(T-a,.05*T),None,max(T-a,.05*T)/T) # narrow
    return (T-a,a,None)
def run(lanes,step=20.):
    """lanes: lists of launches or ('dep',lane,count): wait until that lane has finished count launches"""
    pos=[0]*len(lanes);cur=[None]*len(lanes);done=[0]*len(lanes);t=0.
    turns=0
    while True:
        turns+=1
        if turns>200000: raise SystemExit(f'stuck t={t} cur={cur} pos={pos} len={[len(l) for l in lanes]}')
        for i,L in enumerate(lanes):
            while cur[i] is None and pos[i]<len(L):
                x=L[pos[i]]
                if x[0]=='dep':
                    if done[x[1]]>=x[2]: pos[i]+=1;continue
                    break
                w,a,c=prof(x);cur[i]=[w,a,c]
        act=[i for i in range(len(lanes)) if cur[i]]
        if not act:
            assert all(p==len(L) for p,L in zip(pos,lanes)),'deadlock';return t
        want={i:(cur[i][2] if cur[i][1] is None else (1. if cur[i][0]>=cur[i][1] else max(.02,math.sqrt(cur[i][0]/cur[i][1])))) for i in act}
        left=1.;share={};todo=sorted(act,key=lambda i:want[i])
        for j,i in enumerate(todo): share[i]=min(want[i],left/(len(todo)-j));left-=share[i]
        dt=min([step]+[cur[i][0]/share[i] for i in act]);t+=dt
        for i in act:
            cur[i][0]-=share[i]*dt
            if cur[i][0]<=1e-6: cur[i]=None;pos[i]+=1;done[i]+=1
def scale(L,f): return [(x[0],x[1],x[2],prof(x)[0]*f+(prof(x)[1] or 0) if prof(x)[1] is not None else x[3]) for x in L]
def att(b,mode):
    # chains start at every q5k_1280
    idx=[i for i,x in enumerate(b) if x[0]=='q5k_1280'];pre=b[:idx[0]];ch=[b[i:j] for i,j in zip(idx,idx[1:]+[len(b)])]
    tail=[x for x in ch[-1] if x[0]=='copy'];ch[-1]=[x for x in ch[-1] if x[0]!='copy']
    if mode=='base': return run([b])
    if mode=='two': return run([pre+[]])+run([ch[0],ch[1]] if len(ch)>1 else ch)+run([tail])
    if mode=='half': # each strip as two halves, one per lane: memory as today
        return run([pre])+run([sum((scale(c,.5) for c in ch),[]) for _ in(0,1)])+run([tail])
def exp(b,mode):
    if mode=='base': return run([b])
    g=[i for i,x in enumerate(b) if x[0]=='gather'];pre=b[:g[0]];w=[b[i:j] for i,j in zip(g,g[1:]+[len(b)])]
    e=next(i for i,x in enumerate(w[-1]) if x[0]=='reduce_dir');red=w[-1][e:];w[-1]=w[-1][:e]
    red+= [x for c in w for x in c if x[0]=='reduce_dir'];w=[[x for x in c if x[0]!='reduce_dir'] for c in w]
    if mode=='mix':
        q=[]
        for c in w:
            for op in('gu','dn'):
                k=[x for x in c if x[0].startswith(op)]
                if op=='dn': q+=[x for x in c if x[0]=='act']+k
                elif k:
                    W=sum(prof(x)[0] for x in k);q+=[x for x in c if x[0] in('gather','copy','kfd_memcpy_u32')]+[('mix',0,0,W+FIX.get((k[0][0],1536),400))] ;FIX['mix',0]=400.
        return run([pre+q+red])
    i=next(i for i,x in enumerate(pre) if x[0]=='gu_q5k_k16') if any(x[0]=='gu_q5k_k16' for x in pre) else len(pre)
    head,shared=pre[:i],pre[i:]
    if mode=='two': lanes=[[],[]]; [lanes[(j+1)%2].extend(c) for j,c in enumerate(w)];lanes[0]=shared+lanes[0]
    else: # half: every wave split in two equal halves
        h=sum((scale(c,.5) for c in w),[]);lanes=[scale(shared,.5)+h,scale(shared,.5)+h]
    return run([head])+run(lanes)+run([red])
if __name__=='__main__':
    tot=defaultdict(float);real=defaultdict(float);per=defaultdict(lambda:[0.]*3)
    for s in sorted(M)[:int(sys.argv[2]) if len(sys.argv)>2 else 40]:
        for ph,f,modes in(('attention',att,('base','two','half')),('experts',exp,('base','mix','two','half'))):
            m=[x for x,_ in M[s]];i=m.index(ph);lo,hi=M[s][i][1]/1e3,M[s][i+1][1]/1e3;v={k:[0]*3 for k in modes};tr=[0]*3
            for r in range(3):
                for b in batches(s,r):
                    if ph=='attention' and any(x[0]=='q5k_4096' for x in b) or ph=='experts' and any(x[0]=='gather' for x in b):
                        tr[r]+=sum(x[3] for x in b)
                        for k in modes: v[k][r]+=f(b,k)
            real[ph,'trace']+=max(tr)/1e3;real[ph,'wall']+=(hi-lo)/1e3
            for k in modes: tot[ph,k]+=max(v[k])/1e3
    print('ms per prompt, sum over layers of the slowest card');print(dict((k,round(x)) for k,x in real.items()));print(dict((k,round(x)) for k,x in tot.items()))
