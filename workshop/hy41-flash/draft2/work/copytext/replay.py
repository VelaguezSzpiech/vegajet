"""replay.py   Copied drafts on stored outputs of the model (CPU, no cards). Accepted tokens are exact for copied drafts and for en, code, tool, de (stored drafts of the reference).
copyedit, toolloop, own, long have no stored drafts: a draft-model round there emits `NEURAL` tokens on average with 4 rows (measured in copy1 where known, else the mean of code).
Pass times MEASURED ram1b for 1 to 4 rows; from 5 on +2000 us a row (assumption of the order). tok/s DERIVED."""
import sys, re, numpy as np
sys.dont_write_bytecode=True
H='/srv/dev/projects/hy41-flash/'; sys.path.insert(0,H+'ffn/work/verify')
import policy as V
C={1:7868,2:10250,3:12595,4:14491}; X=float(sys.argv[1]) if len(sys.argv)>1 else 2000.
for k in range(5,9): C[k]=C[4]+X*(k-4)
D=1500.; CONF=.80; HOST=50.
class T: pass
def out(name,log):
    for l in open(H+log,errors='replace'):
        m=re.match(r'\s*case (\w+): (\d+) tokens in, out: ([\d ]+)',l)
        if m and m[1]==name: return int(m[2]),[int(v) for v in m[3].split()]
def texts():
    R={}
    for n,x in V.load().items(): R[n]=dict(t=x.t,P=x.P,ok=x.ok,conf=x.conf,last=x.A[-1])
    for n,f,log,neu in (('copyedit','ffn/work/copy/copyedit.i32','draft2/work/cards/copy1.log',None),('toolloop','ffn/work/copy/toolloop.i32','draft2/work/cards/copy1.log',None),
                        ('own','synth/work/own140.i32','draft/work/cards/loop2.log',None),('long','ref/work/golden/long.i32','draft/work/cards/loop2.log',None)):
        P,o=out(n,log); pr=[int(v) for v in np.fromfile(H+f,dtype=np.int32)[:P]]; assert len(pr)==P; R[n]=dict(t=pr+o,P=P,ok=None,last=P+len(o)-9)
    return R
def find(t,n,lo,near=None,span=0,nlo=1):
    """as copy_drafts: text t[:n]; returns (length, place of what follows). near: a match of nlo tokens is enough within span tokens of the place the last copy came from"""
    best=0;at=0
    for p in range(n-2,-1,-1):
        if t[p]!=t[n-1]: continue
        l=1
        while l<16 and l<=p and t[p-l]==t[n-1-l]: l+=1
        if l>best: best,at=l,p
        if best>=16: break
    if best>=lo: return best,at+1
    if near is not None:
        b=(0,0,0)
        for p in range(max(0,near-span),min(n-2,near+span)+1):
            l=0
            while l<16 and l<=p and t[p-l]==t[n-1-l]: l+=1
            if l>=nlo: b=max(b,(l,-abs(p+1-near),p+1))
        if b[0]: return b[0],b[2]
    return 0,0
def play(x,rule,lo=5,near=False,span=24,nlo=2,neural=3.4,off=1,st=None):
    """rule(length) -> drafts to copy. Returns tokens, us, rounds, copied rounds, offered, right"""
    N=us=R=cr=co=ok=0; t=x['t']; F={}
    for o in range(off):
        a=x['P']-1+1+o-1+0; a=x['P']+o; frac=0.; src=None                         # a = index of the known token whose successor is wanted
        a-=0
        while a<=x['last']:
            l,p=find(t,a+1,lo,src if near else None,span,nlo) if lo<99 else (0,0); m=min(rule(l),7) if l else 0
            if m:
                d=[]
                for i in range(m): q=p+i; d.append(t[q] if q<=a else d[q-a-1])
                g=0
                while g<m and d[g]==t[a+1+g]: g+=1
                us+=C[m+1]; cr+=1; co+=m; ok+=g; src=p+g+1
                if st is not None: st.append((l,sum(1 for _ in range(g)),m))
            elif x['ok'] is not None:
                if a in x['conf']:
                    q=np.cumprod(x['conf'][a][:3]); k=int((q>=CONF).sum()); g=int(x['ok'][a][:k].sum()); us+=C[k+1]+D
                else: k=g=0; us+=C[1]+D
                if src is not None: src+=g+1
            else:
                frac+=neural-1; g=min(3,int(frac)); frac-=g; us+=C[4]+D
                if src is not None: src+=g+1
            us+=HOST; R+=1; N+=g+1; a+=g+1
    return N,us,R,cr,co,ok
if __name__=='__main__':
    Z=texts(); NEU={'copyedit':46/13,'toolloop':2.55,'own':2.55,'long':2.55}
    def line(name,rule,**k):
        s=f'{name:34s}'
        for n in ('copyedit','toolloop','en','code','tool','de','own','long'):
            r=play(Z[n],rule,neural=NEU.get(n,0),off=4,**k); s+=f' {n} {1e6*r[0]/r[1]:.0f} ({100*r[3]/r[2]:.0f}%)'
        print(s,flush=True)
    print('check: copyedit rounds',play(Z['copyedit'],lambda l:3,neural=46/13)[2:],' en',play(Z['en'],lambda l:3)[2:],' code',play(Z['code'],lambda l:3)[2:],' toolloop',play(Z['toolloop'],lambda l:3)[2:])
    print('\ntok/s (share of rounds copied); four start places')
    line('draft model only',lambda l:0,lo=99)
    for lo in (2,3,4,5,6,8,12): line(f'copy, match >= {lo}, 3 drafts',lambda l:3,lo=lo)
    for span,nlo in ((8,1),(24,1),(24,2),(64,2)): line(f'  + return to source +-{span}, {nlo} equal',lambda l:3,near=True,span=span,nlo=nlo)
    for w in (5,8,12,16):
        for m in (5,7): line(f'copy >= 5; {m} drafts from length {w}',lambda l:m if l>=w else 3)
    for w in (8,16): line(f'  7 from {w} + return +-24, 2',lambda l:7 if l>=w else 3,near=True)
    print('\nright in a row out of 7, by length of the match (every place of the answer)')
    for n in Z:
        x=Z[n]; b={}
        for a in range(x['P'],x['last']+1):
            l,p=find(x['t'],a+1,1)
            if not l: continue
            d=[];g=0
            for i in range(7): q=p+i; d.append(x['t'][q] if q<=a else d[q-a-1])
            while g<7 and d[g]==x['t'][a+1+g]: g+=1
            b.setdefault('1-2' if l<3 else '3-4' if l<5 else '5-7' if l<8 else '8-15' if l<16 else '16+',[]).append(g)
        T0=x['last']+1-x['P']; print(f'{n:9s}',' | '.join(f'{k}: {100*len(b[k])/T0:.0f}% of places, mean {np.mean(b[k]):.1f}, >=3 {100*np.mean([g>=3 for g in b[k]]):.0f}%, 7 {100*np.mean([g==7 for g in b[k]]):.0f}%' for k in ('1-2','3-4','5-7','8-15','16+') if k in b))
