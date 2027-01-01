"""early8.py: like earlyqueue.py with 8-bit guesses. When may an early fetch start, and what does the whole step gain? Data: run early1 (12 held-out texts, 40 layers).
A  layer's own router before its attention, attention output of the last known token as stand-in (head start = attention)
B  layer's own router before the experts of the layer BEFORE run: its router input + (input of L - input of L-1) of the last known token (head start = experts of L-1 + attention of L)
B0 like B without the stand-in.  Queue: one fetch at a time (each expert is split over the three links), 218 us, wrong ones occupy it too; 236 slots LRU, wrong ones push others out.
One and two rows (two consecutive tokens; stand-in then comes from the token before the step). DERIVED."""
import sys,collections; P='/srv/dev/projects/ds41-iq1m/clprose/work/'; sys.path[:0]=[P,P+'coldmem']
import time; import numpy as np
from exact import mat
import ctypes; LIB=ctypes.CDLL(P+'coldmem/mm8.so')
def dot(y,g):
    y=np.ascontiguousarray(y,'f4'); k=np.empty((len(y),len(g)),'f4'); v=lambda a:a.ctypes.data_as(ctypes.c_void_p); Z=ctypes.c_size_t; LIB.mm8(v(y),v(g),v(k),Z(len(y)),Z(len(g)),Z(5120)); return k
C=P+'coldmem/'; REC=np.dtype([('L','u4'),('pos','u4'),('g','f4'),('x','f4',5120),('d','f4',5120)]); D=np.memmap(C+'early.bin',REC,'r')
R=collections.defaultdict(dict)
for l in open(C+'cap/all.trace'): a=list(map(int,l.split())); R[a[0]][a[1]]=a[2:]
seg=[(int(a[1]),int(a[2])) for a in (l.split() for l in open(C+'cap/segments'))]; n=sum(s[1] for s in seg); D=D[len(D)-40*n:]
hot=np.zeros((40,384),bool)
for l in open('/srv/dev/projects/ds41-iq1m/dsdense/work/qual6/place/S315_draft240GiB.place'): a,b,_,h=l.split(); hot[int(a),int(b)]=h=='1'
txt=np.concatenate([[t]*k for t,(s,k) in enumerate(seg)]); real=[[R[s+p][L] for L in range(40)] for s,k in seg for p in range(k)]
def lag(a,j):
    y=np.zeros_like(a); ok=np.r_[[False]*j,txt[j:]==txt[:-j]]; y[ok]=a[:-j][ok[j:]]; return y
G={}; up=None
for L in range(40):
    d=D[L::40]; x,a,g=d['x'].astype('f4'),d['d'].astype('f4'),d['g'][:,None]; u=x+g*a
    W=mat(f'blk.{L}.ffn_gate_inp.weight').astype('f4'); W=np.ascontiguousarray(W); assert W.shape==(384,5120); w=mat(f'blk.{L}.ffn_norm.weight').astype('f4').ravel(); b=mat(f'blk.{L}.exp_probs_b.bias').astype('f4').ravel()
    def top(y): y=y/np.sqrt((y*y).mean(1,keepdims=True)+1e-20)*w; k=np.sqrt(np.logaddexp(0,dot(y,W)))+b; return np.argsort(-k,1)[:,:8]
    G['control',1,L]=G['control',2,L]=top(u)
    for j in (1,2):
        G['A',j,L]=top(x+g*lag(a,j))
        if L: G['B',j,L]=top(up+lag(u-up,j)); G['B0',j,L]=top(up)
        else: G['B',j,L]=G['B0',j,L]=np.zeros((n,0),int)
    up=u
    if L%10==9: print('layer',L,round(time.process_time()),'s',flush=True)
hit=lambda k,j:np.mean([len(set(real[i][L])&set(G[k,j,L][i][:6].tolist()))/6 for L in range(1,40) for i in range(n)])
print('real experts among the first 6: '+', '.join(f'{k} known token {j} back {hit(k,j):.3f}' for k in ('control','A','B','B0') for j in (1,2)),flush=True)
def sim(k,rows,m,attn,ffn,T=218.,delay=80.):
    wait=need=good=waste=steps=0
    for t in range(len(seg)):
        c=collections.OrderedDict(); idx=np.where(txt==t)[0]; now=busy=0.; arr={}
        for q in range(0,len(idx)-rows+1,rows):
            on=q>=16; steps+=on; prev=now
            for L in range(40):
                want=list(dict.fromkeys(e for r in range(rows) for e in real[idx[q+r]][L] if not hot[L,e])); router=now+attn; first=[]
                if k: # guesses of a step's rows, best first
                    first=[e for z in range(m) for r in range(rows) for e in G[k,r+1,L][idx[q+r]][z:z+1].tolist() if not hot[L,e]]; first=list(dict.fromkeys(first))
                    t0=(now if k in('A','control') else prev)+delay
                    for e in first:
                        if (L,e) not in c: busy=max(busy,t0)+T; arr[L,e]=busy; waste+=on*(e not in want); good+=on*(e in want); need+=on*(e in want)
                        c[L,e]=1; c.move_to_end((L,e))
                end=router
                for e in want:
                    if (L,e) not in c: busy=max(busy,router)+T; arr[L,e]=busy; need+=on
                    c[L,e]=1; c.move_to_end((L,e)); end=max(end,arr[L,e])
                while len(c)>236: c.popitem(False)
                wait+=on*(end-router); prev=end if k in('A','control') else end; now=end+ffn
    return wait/steps,need/steps,good/max(need,1),waste/steps
full=(seg,txt)
for rows,attn,ffn,ds in ((1,120,160,(114,132,160)),(2,190,290,(185,205,250))):
    z=sim(None,rows,0,attn,ffn)
    for dl in ds:
        for m in (5,6): v=sim('B0',rows,m,attn,ffn,delay=dl); print(f'{rows} row(s) B0 first {m}, start {dl} us late: waits {z[0]:.0f} -> {v[0]:.0f} us, gain {z[0]-v[0]:.0f} us; early {v[2]:.2f}, for nothing {v[3]:.2f} per step',flush=True)
    keep=seg; g=[]
    for t in range(len(keep)):
        real_txt=txt; seg=[0]; txt=np.where(real_txt==t,0,-1); p=sim(None,rows,0,attn,ffn); q=sim('B0',rows,6,attn,ffn,delay=ds[0]); g.append((round(p[0]),round(p[0]-q[0]))); txt=real_txt; seg=keep
    print('   per text (waits before, gain):',g,flush=True)
