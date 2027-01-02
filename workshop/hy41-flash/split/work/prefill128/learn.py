# learn.py   44 arms of diag1: card (mean of both medians), simulator (replay.log), fit of lane pq2 (fit2.py), and a correction on top of the simulator
import re,numpy as np,itertools
def rd(f): return {m[2].strip():(m[1],(float(m[3])+float(m[4]))/2) for m in re.finditer(r'^([ABCD]) (.{52}) forwards +([\d.]+) +[\d.]+  backwards +([\d.]+)',open(f,errors='replace').read(),re.M)}
C=rd('../cards/diag1.log'); S=rd('replay.log'); D=dict(qa=(1024,3072),gate=(5632,3072),kv=(576,3072),out=(3072,5632),rd=(1536,3072),sg=(512,3072),su=(512,3072),sd=(3072,512),rt=(512,3072))
R=[]
for n in C:
    N=int(m[1]) if (m:=re.search(r'(\d+) rows',n)) else 128; lds='lds' in n; new=' new' in n; p=re.search(r'(\d+) pieces',n)
    if 'NOT added' in n or 'neither' in n: M=[('rt',128)]; kind='C'
    elif n.startswith(('router |','rd+')): M=[('rt',128),('rd',512),('sg',512),('su',512)] if 'old' in n else [('rt',256),('rd',256 if lds else 512),('sg',256 if lds else 512),('su',256 if lds else 512)] if lds or '512' in n else [('rt',128),('rd',256),('sg',256),('su',256)]
    elif n.startswith('qa'): M=[('qa',512),('gate',512),('kv',128)] if 'old' in n else [('qa',256),('gate',256),('kv',256)] if lds else [('qa',512),('gate',512),('kv',256)] if '512' in n else [('qa',256),('gate',256),('kv',128)]
    elif n.startswith('out'): M=[('out',256 if N==32 else 512)]
    elif n.startswith('shared'): M=[('sd',512 if '1 piece' in n else 128)]
    else: M=[('rt' if n.startswith('router') else 'kv',3072//int(p[1]) if p else 128)]
    G=N//32; arith=wmb=pmb=waves=0; K=0
    for m,ch in M: r,c=D[m]; k=-(-c//ch); K=max(K,k); arith+=r*c*N/6624e3; wmb+=r*G*(c*4 if m=='rt' else c*17/16)/1e6; pmb+=0 if lds else r*N*k*4/1e6; waves+=r//64*G*k
    kind='stored only' if 'NOT added' in n else 'no sums' if 'neither' in n else 'local sums' if lds else 'new' if new else 'today'
    fit=arith+wmb+10*pmb+(0 if lds else 3.9*K); R.append(dict(n=n,k=kind,N=N,card=C[n][1],sim=S[n][1],fit=fit,arith=arith,w=wmb,p=pmb,K=K,waves=waves))
if __name__=='__main__':
    print(f"{'arm':52} {'kind':11} card   sim   fit  card-sim  MBpart K waves")
    for r in R: print(f"{r['n']:52} {r['k']:11} {r['card']:5.0f} {r['sim']:5.0f} {r['fit']:5.0f} {r['card']-r['sim']:6.0f}  {r['p']:5.1f} {r['K']:2} {r['waves']}")
    err=lambda f,s:np.mean([abs(f(r)/r['card']-1) for r in s])
    for k in ('today','new','local sums'): s=[r for r in R if r['k']==k]; print(k,len(s),'mean error: simulator %.0f %%, fit %.0f %%'%(100*err(lambda r:r['sim'],s),100*err(lambda r:r['fit'],s)))
    F={'1':lambda r:1,'MB partials':lambda r:r['p'],'MB weights':lambda r:r['w'],'pieces':lambda r:r['K'] if r['p'] else 0,'kwaves':lambda r:r['waves']/1e3,'arith':lambda r:r['arith'],'rowsets joined':lambda r:0}
    for k in ('today','new'):
        s=[r for r in R if r['k']==k]; y=np.array([r['card']-r['sim'] for r in s]); w=1/np.array([r['card'] for r in s]); out=[]
        for q in (1,2,3):
            for c in itertools.combinations(['1','MB partials','MB weights','pieces','kwaves','arith'],q):
                A=np.array([[F[f](r) for f in c] for r in s]); e=[]
                for i in range(len(s)): j=[x for x in range(len(s)) if x!=i]; b=np.linalg.lstsq(A[j]*w[j,None],y[j]*w[j],rcond=None)[0]; e.append(abs((A[i]@b-y[i])*w[i]))
                b=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]; out.append((np.mean(e),q,c,np.round(b,1)))
        for q in (1,2,3): x=min((o for o in out if o[1]==q),key=lambda o:o[0]); print(k,'left-out error %.0f %%'%(100*x[0]),dict(zip(x[2],map(float,x[3]))))
