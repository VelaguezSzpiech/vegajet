# early.py TILE FLIP1 FLIP2 (.f32 of iq_state_rows): is the layer-8-key ratio of 1.61 at 2,048 words a border effect or a low floor?
import numpy as np,sys
def load(f):
    r=np.fromfile(f,'f4'); N=len(r)//10; N=len(r)//10*2 if 0 else None
    # rows: 6 arrays of n/2, 2 of n -> 5n
    n=len(r)//5; P={};o=0
    for l,ra in((2,2),(8,2),(14,2),(20,1)):
        for k in('key','kv'): P[l,k]=r[o:o+n//ra]; o+=n//ra
    assert o==len(r); return n,P
(nt,t),(n1,a),(n2,b)=map(load,sys.argv[1:4]); print('words',nt,n1,n2)
med=lambda x:float(np.median(x))
for l in(8,14,20):
  for k in('key','kv'):
    ra=1 if l==20 else 2
    print(f'\nlayer {l} {k}: block of words | equal %: tile f1 f2 | median: tile f1 f2 | ratio | median of changed rows only: tile f1 f2 | ratio')
    for s in range(0,4096,256):
        c=[x[l,k][s//ra:(s+256)//ra] for x in(t,a,b)]; eq=[100*(x==0).mean() for x in c]; m=[med(x) for x in c]; h=[med(x[x>0]) if (x>0).any() else 0 for x in c]
        f=(m[1]+m[2])/2; g=(h[1]+h[2])/2
        print(f'{s:5d} | {eq[0]:5.1f} {eq[1]:5.1f} {eq[2]:5.1f} | {m[0]:.4f} {m[1]:.4f} {m[2]:.4f} | {m[0]/f if f else 0:5.2f} | {h[0]:.4f} {h[1]:.4f} {h[2]:.4f} | {h[0]/g if g else 0:5.2f}')
# fine blocks at the borders, against the spread of all blocks of the same size
print('\nborders, mean relL2 of 32 words, tile and mean of the flips; rank of the tile/flip difference among all 32-word blocks of 0..4096')
for l in(8,14,20):
  for k in('key','kv'):
    ra=1 if l==20 else 2; w=32//ra; B=lambda x:x[l,k][:4096//ra].reshape(-1,w).mean(1); T=B(t);F=(B(a)+B(b))/2; d=T-F; rk=d.argsort().argsort()/(len(d)-1)
    print(l,k,' '.join(f'{p}:{T[p//32]:.3f}/{F[p//32]:.3f}({rk[p//32]:.2f})' for p in(1216,1248,1280,1312,1984,2016,2048,2080,2528,2560,2592)))
# cumulated ratio as the rule sees it
print('\nratio of the medians over words 0..N (rule), and over the window N-1024..N')
for l in(8,14,20):
  for k in('key','kv'):
    ra=1 if l==20 else 2; R=lambda s,e:med(t[l,k][s//ra:e//ra])/((med(a[l,k][s//ra:e//ra])+med(b[l,k][s//ra:e//ra]))/2)
    print(l,k,' '.join(f'{N}:{R(0,N):.2f}/{R(N-1024,N):.2f}' for N in(1024,1536,2048,2560,3072,3584,4096)))
# Sampling: bootstrap of the ratio at 2,048 by blocks of 64 words
g=np.random.default_rng(1)
for e in(2048,4096):
    x=[v[8,'key'][:e//2].reshape(-1,32) for v in(t,a,b)]; q=[]
    for _ in range(4000):
        i=g.integers(0,len(x[0]),len(x[0])); q.append(np.median(x[0][i])/((np.median(x[1][i])+np.median(x[2][i]))/2))
    print('layer 8 keys, words 0..',e,'ratio 95%% range by resampling 64-word blocks: %.2f to %.2f'%tuple(np.percentile(q,[2.5,97.5])))
x=[np.sort(v[8,'key'][:1024]) for v in(t,a,b)]
print('layer 8 keys, 0..2048: quantiles 30 40 50 60 70 80 90 %:',*[' '.join('%.3f'%v[int(p*1024)] for p in(.3,.4,.5,.6,.7,.8,.9)) for v in x],sep='\n')
