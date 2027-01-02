"""Live card draft (drafttrace1, 98 places whose text is proven equal) against CPU: agreement of single draft words up to the first difference. Much finer than counting right words. For scale the one-card body run (same input rows, exact head)."""
import re,numpy as np,os
R='/srv/dev/projects/ds41-iq1m/'; z=np.load(R+'clprose/work/cache/all16.npz'); T={}
for k in z.files: n,f=k.split('/'); T.setdefault(n,{})[f]=z[k]
s=open(R+'clrace3/work/cards/drafttrace1.log',errors='replace').read(); D={};S=[];out=[]
for l in s.split('\n'):
    m=re.match(r'SPEC DRAFT pos=(\d+) .*?ids=([\d,]+) ',l)
    if m: D[int(m[1])]=list(map(int,m[2].split(',')))
    m=re.match(r'SPEC STEP (\S+) (\S+) s=\d+ rows=(\d) keep=(\d)',l)
    if m: S.append((m[1],m[2],int(m[3]),int(m[4])))
    m=re.match(r'MEASURED SPEC (\S+) (\S+) prompt=(\d+) tokens',l)
    if m:
        if D and m[2] in T:
            t=T[m[2]]; ids=t['ids']; pos=int(m[3])
            for _,_,rows,keep in [x for x in S if x[0]==m[1] and x[1]==m[2]]:
                d=D.get(pos)
                if d is None or pos+6>len(ids): break
                acc=0
                while acc<5 and d[acc]==ids[pos+1+acc]: acc+=1
                if rows==6 and acc!=keep-1: break
                k=pos-int(t['a'][0])
                if 0<=k<len(t['a']) and 'prune' not in m[1]: out.append((m[2],k,d))
                pos+=keep
        D={};S=[]
print(len(out),'live places')
def same(a,b): return int(np.cumprod(np.array(a)==np.array(b)).sum())
def rep(name,rows): # rows: (words a, words b, truth) ; words right and equal words up to the first difference. Teacher forced and free agree only while the draft follows the text: compare inside the prefix right in b, plus the word after it
    e=[];n=[];w1=[];h=[]
    for a,b,t in rows:
        r=same(b,t); m=min(r+1,5); w1.append(a[0]==b[0]); n.append(m); q=same(a[:m],b[:m]); e.append(q if q<m else m); h.append(same(a,t)-r)
    e=np.array(e);n=np.array(n);h=np.array(h,float); f=(e<n); print(f'{name:44} {len(rows):4} places | word 1 equal {np.mean(w1):.3f} | first difference somewhere in the followed words {f.mean():.3f} +- {(f.mean()*(1-f.mean())/len(f))**.5:.3f} | right words {h.mean():+.3f} +- {h.std(ddof=1)/len(h)**.5:.3f}')
tr=lambda n,k: T[n]['ids'][T[n]['a'][k]+1:T[n]['a'][k]+6]
rep('LIVE card / CPU original',[(d,T[n]['lin_id'][k,:,0],tr(n,k)) for n,k,d in out])
K={n:np.load(f'k3_{n}.npy') for n in T if os.path.exists(f'k3_{n}.npy')}
o=[x for x in out if x[0] in K]
if o: rep('LIVE card / CPU quantised (k3)',[(d,K[n][k],tr(n,k)) for n,k,d in o]); rep('CPU quantised / CPU original, same places',[(K[n][k],T[n]['lin_id'][k,:,0],tr(n,k)) for n,k,d in o])
for n,i in (('prose1','iq1s/work/dbench/in_prose1'),('prose1t','dspark/work/mkin_prose1t')):
    a=np.fromfile(R+i+'/anchor.bin','i4')-int(T[n]['a'][0]); X=np.load(f'body_{n}_card_new.npy'); O=np.load(f'body_{n}_orig.npy'); rep(f'BODY card / CPU original {n}',[(X[j],O[j],tr(n,k)) for j,k in enumerate(a)])
    if n in K: rep(f'BODY card / CPU quantised {n}',[(X[j],K[n][k],tr(n,k)) for j,k in enumerate(a)])
if K:
    for g in ('prose','code'):
        r=[(K[n][k],T[n]['lin_id'][k,:,0],tr(n,k)) for n in K if n.startswith(g) for k in range(len(K[n]))]
        if r: rep(f'CPU quantised / CPU original, all {g}',r)
