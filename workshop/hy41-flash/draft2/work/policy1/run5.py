from sim import *
S={}
for t in ('code','en'): S[t]=npz(t)
S['tool']=loop('loop3','tool'); S['de']=loop('loop2','de')
# copy agreement: does the text seen so far (plus earlier drafts) end like an earlier place that went on with d[m]?
def agree(ctx,d,m,kmin):
    t=ctx+d[:m]; c=copyd(t,1,kmin); return 0 if c is None else (1 if c[0]==d[m] else -1)
X={}
for name,(F,nin,Dd) in S.items():
    rows=[]
    for a,(d,c) in Dd.items():
        if a+1>=len(F): continue
        ctx=F[:a+1]; p=1
        for m in range(3):
            if a+1+m>=len(F): break
            p*=c[m]
            y=int(d[m]==F[a+1+m])
            rows.append((m,c[m],p,[agree(ctx,d,m,k) for k in (1,2,3)],y))
            if not y: break
    X[name]=rows
def feats(m,c,p,ag):
    l=lambda v: np.log(np.clip(v,1e-6,1-1e-6)/(1-np.clip(v,1e-6,1-1e-6)))
    f=[1,l(c),m==0,m==1,m==2]
    for g in ag: f+= [g==1,g==-1]
    return np.array(f,float)
def fit(rows,cols=None):
    A=np.array([feats(*r[:4]) for r in rows]); y=np.array([r[4] for r in rows],float)
    if cols: A=A[:,cols]
    w=np.zeros(A.shape[1])
    for it in range(60):
        p=1/(1+np.exp(-A@w)); g=A.T@(y-p)-0.3*w; Hs=(A*(p*(1-p))[:,None]).T@A+0.3*np.eye(len(w)); w+=np.linalg.solve(Hs,g)
    return w
def nll(rows,pred):
    return np.mean([-(r[4]*np.log(pred(r))+(1-r[4])*np.log(1-pred(r))) for r in rows])
allr=sum(X.values(),[])
for name in X:
    train=sum((v for k,v in X.items() if k!=name),[])
    w0=fit(train,list(range(5))); w1=fit(train)
    print(name,'nll raw conf %.3f, recal %.3f, with copy agreement %.3f'%(nll(X[name],lambda r:np.clip(r[1],1e-4,1-1e-4)), nll(X[name],lambda r:1/(1+np.exp(-feats(*r[:4])[:5]@w0))), nll(X[name],lambda r:1/(1+np.exp(-feats(*r[:4])@w1)))))
for k in range(3):
    for g in (1,0,-1):
        v=[r[4] for r in allr if r[3][k]==g]; c=[r[1] for r in allr if r[3][k]==g]
        print('kmin',k+1,'agree',g,len(v),'right %.3f mean conf %.3f'%(np.mean(v),np.mean(c)) if v else '')
# simulate: predictor leave-one-text-out, rows by cumulative threshold or by cost
def run(name,w,mode,par):
    F,nin,Dd=S[name]
    end=nin+NG[name]-1; pos=nin; us=0; tok=0
    while pos<end:
        k=min(4,end-pos); cp=copyd(F[:pos+1],k-1,5) if k>1 else None
        if cp: d=cp
        elif k>1:
            us+=D; dd,cc=Dd.get(pos,([],[])); ctx=F[:pos+1]; P=[]; p=1
            for m in range(len(dd)):
                p=1/(1+np.exp(-feats(m,cc[m],0,[agree(ctx,dd,m,q) for q in (1,2,3)])[:len(w)]@w)); P.append(p)
            if mode=='thr':
                n=0;q=1
                while n<len(P) and q*P[n]>=par: q*=P[n]; n+=1
                k=min(k,n+1)
            else: k=min(k,cost_aware(par/1e6)(P)) if P else 1
            d=dd[:k-1]
        else: d=[]
        us+=H+C[k-1]; a=0
        while a<k-1 and F[pos+1+a]==d[a]: a+=1
        pos+=1+a; tok+=1+a
    return 1e6*tok/us
for mode,pars in (('thr',(.1,.2,.3,.35,.4,.45,.5,.55)),):
    for par in pars:
        for cols,label in ((5,'recal'),(None,'agree')):
            r={}
            for name in S:
                train=sum((v for k,v in X.items() if k!=name),[])
                r[name]=run(name,fit(train,list(range(5)) if cols else None),mode,par)
            print(mode,par,label,{k:round(float(v),1) for k,v in r.items()},'gm %.1f'%np.exp(np.mean(np.log(list(r.values())))))
