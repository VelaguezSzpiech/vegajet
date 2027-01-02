from data import *
C=[6917,9033,10649,11917]; D=1268; H=57
def copyd(t,want,kmin=5,kmax=16):
    n=len(t); best=0; at=0
    p=n-2
    while p>=0 and best<kmax:
        if t[p]==t[-1]:
            l=1
            while l<kmax and l<=p and t[p-l]==t[n-1-l]: l+=1
            if l>best: best,at=l,p
        p-=1
    if best<kmin: return None
    d=[]
    for i in range(want):
        q=at+1+i; d.append(t[q] if q<n else d[q-n])
    return d
def sim(F,nin,Dd,ngen,policy,copy=5,maxk=4,draftc=None,C=C,verbose=False):
    start=nin  # tokens[0..nin-1] prompt; first new token already made by the prompt pass
    pos=nin; end=nin+ngen-1  # positions computed: pos..end-1
    us=0; rounds=0; taken=0; offered=0; hist=[0]*9; miss=0; ncopy=0; tokens=0
    while pos<end:
        k=min(maxk,end-pos); d=None; cp=None
        if copy and k>1: cp=copyd(F[:pos+1],k-1,copy)
        if cp: d=cp; us+=0; ncopy+=1
        elif k>1:
            us+=D
            if pos in Dd:
                dd,cc=Dd[pos]; k=min(k,policy(cc)); d=dd[:k-1]
            else: miss+=1; k=1; d=[]
        else: d=[]
        us+=H+C[k-1]; offered+=k-1; hist[k]+=1
        a=0
        while a<k-1 and F[pos+1+a]==d[a]: a+=1
        taken+=a; pos+=1+a; tokens+=1+a; rounds+=1
    return dict(toks=1e6*tokens/us, rounds=rounds, acc=taken/rounds, off=offered/rounds, hist=hist[1:5], miss=miss, copy=ncopy, tokens=tokens)
def rows_for(t):
    def f(c):
        p=1;n=0
        while n<len(c) and p*c[n]>=t:
            p*=c[n]; n+=1
        return n+1
    return f
def cost_aware(lam, gamma=1.0, C=C, D=0):
    # maximise E[tokens]-lam*C(k); lam in tokens per us
    def f(c):
        p=1; E=1; best=1-lam*C[0]; bk=1
        for m in range(len(c)):
            p*=c[m]**gamma; E+=p; v=E-lam*C[m+1]
            if v>best: best,bk=v,m+2
        return bk
    return f
NG={'code':240,'en':240,'tool':160,'de':160}
