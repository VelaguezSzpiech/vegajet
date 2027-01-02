"""earlyram.py: like earlyqueue.py, but only the RAM experts of a layer are scored; named = score above the last known token's sixth best real score + margin. When may an early fetch start, and what does the whole step gain? Data: run early1 (12 held-out texts, 40 layers).
A  layer's own router before its attention, attention output of the last known token as stand-in (head start = attention)
B  layer's own router before the experts of the layer BEFORE run: its router input + (input of L - input of L-1) of the last known token (head start = experts of L-1 + attention of L)
B0 like B without the stand-in.  Queue: one fetch at a time (each expert is split over the three links), 218 us, wrong ones occupy it too; 236 slots LRU, wrong ones push others out.
One and two rows (two consecutive tokens; stand-in then comes from the token before the step). DERIVED."""
import sys,collections; P='/srv/dev/projects/ds41-iq1m/clprose/work/'; sys.path[:0]=[P,P+'coldmem']
import time; import numpy as np
from exact import mat
import ctypes; LIB=ctypes.CDLL(P+'coldmem/mm.so')
def dot(y,g):
    y=np.ascontiguousarray(y,'f4'); k=np.empty((len(y),len(g)),'f4'); v=lambda a:a.ctypes.data_as(ctypes.c_void_p); Z=ctypes.c_size_t; LIB.mm(v(y),v(g),v(k),Z(len(y)),Z(len(g)),Z(5120)); return k
C=P+'coldmem/'; REC=np.dtype([('L','u4'),('pos','u4'),('g','f4'),('x','f4',5120),('d','f4',5120)]); D=np.memmap(C+'early.bin',REC,'r')
R=collections.defaultdict(dict)
for l in open(C+'cap/all.trace'): a=list(map(int,l.split())); R[a[0]][a[1]]=a[2:]
seg=[(int(a[1]),int(a[2])) for a in (l.split() for l in open(C+'cap/segments'))]; n=sum(s[1] for s in seg); D=D[len(D)-40*n:]
hot=np.zeros((40,384),bool)
for l in open('/srv/dev/projects/ds41-iq1m/dsdense/work/qual6/place/S315_draft240GiB.place'): a,b,_,h=l.split(); hot[int(a),int(b)]=h=='1'
txt=np.concatenate([[t]*k for t,(s,k) in enumerate(seg)]); real=[[R[s+p][L] for L in range(40)] for s,k in seg for p in range(k)]
def lag(a,j):
    y=np.zeros_like(a); ok=np.r_[[False]*j,txt[j:]==txt[:-j]]; y[ok]=a[:-j][ok[j:]]; return y
K={}; T6={}; up=None
for L in range(40):
    d=D[L::40]; x,a,g=d['x'].astype('f4'),d['d'].astype('f4'),d['g'][:,None]; u=x+g*a
    W=np.ascontiguousarray(mat(f'blk.{L}.ffn_gate_inp.weight').astype('f4')); w=mat(f'blk.{L}.ffn_norm.weight').astype('f4').ravel(); b=mat(f'blk.{L}.exp_probs_b.bias').astype('f4').ravel()
    def key(y,c): y=y/np.sqrt((y*y).mean(1,keepdims=True)+1e-20)*w; return np.sqrt(np.logaddexp(0,dot(y,W[c])))+b[c]
    cold=np.where(~hot[L])[0]; full=np.sort(key(u,np.arange(384)),1)[:,-6]
    T6[L]=full; K['A',L]=(cold,key(x,cold)); K['B0',L]=(cold,key(up,cold)) if L else (cold[:0],np.zeros((n,0),'f4')); up=u
print('RAM experts scored per layer: mean %.0f, most %d; keys %.1f MB in float32'%(np.mean([len(K['A',L][0]) for L in range(40)]),max(len(K['A',L][0]) for L in range(40)),sum(len(K['A',L][0]) for L in range(40))*20480/1e6),flush=True)
def named(k,L,i,j,t,margin):
    if i-j<0 or txt[i-j]!=t: return []
    c,v=K[k,L]; o=np.where(v[i]>T6[L][i-j]+margin)[0]; return [int(c[z]) for z in o[np.argsort(-v[i][o])]]
def sim(k,rows,m,attn,ffn,T=218.,delay=40.):
    wait=need=good=waste=steps=0
    for t in range(len(seg)):
        c=collections.OrderedDict(); idx=np.where(txt==t)[0]; now=busy=0.; arr={}
        for q in range(0,len(idx)-rows+1,rows):
            on=q>=16; steps+=on; prev=now
            for L in range(40):
                want=list(dict.fromkeys(e for r in range(rows) for e in real[idx[q+r]][L] if not hot[L,e])); router=now+attn; first=[]
                if k: # guesses of a step's rows, best first
                    first=list(dict.fromkeys(e for r in range(rows) for e in named(k,L,idx[q+r],r+1,t,m)))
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
for rows,attn,ffn in ((1,120,160),(2,190,290)):
    z=sim(None,rows,0,attn,ffn); print(f'{rows} row(s): no early fetch waits {z[0]:.0f} us per step, {z[1]:.2f} fetches',flush=True)
    for k in ('A','B0'):
        for m in (-.1,-.05,-.02,0.,.02,.05): v=sim(k,rows,m,attn,ffn); print(f'   {k:2s} margin {m:+.2f}, start 40 us late: waits {v[0]:5.0f} us, gain {z[0]-v[0]:5.0f} us | needed {v[1]:.2f}, early {v[2]:.2f}, for nothing {v[3]:.2f}',flush=True)
