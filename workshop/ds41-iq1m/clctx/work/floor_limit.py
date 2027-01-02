# floor_limit.py ROWS [FLIP1 FLIP2] : rows from iq_state_rows (A REF OUT). Spread of the median and which faults a limit relative to the floor sees. CPU only.
# Without flips the tile rows themselves stand in for the floor: this gives the sharpness, not whether the tile state passes.
import numpy as np,sys
N=20480; rng=np.random.default_rng(1)
def load(p):
  r=np.fromfile(p,'f4'); o=0; d={}
  for l,ra in((2,2),(8,2),(14,2),(20,1)):
    for k in('keys','KV'): n=N//ra; d[l,k]=(ra,r[o:o+n]); o+=n
  assert o==len(r); return d
d=load(sys.argv[1]); B=64
for (l,k),(ra,x) in d.items():
  if l==2: continue
  b=x.reshape(-1,B//ra); m=np.median(x)
  boot=lambda words,n=4000: np.array([np.median(b[rng.integers(0,len(b),words//B)]) for _ in range(n)])
  s2,s4,s20=[boot(w).std()/m for w in(2048,4096,20480)]
  # false alarm of R>1.5: tile and two flips drawn from the same rows, 4,096 words each
  t,f1,f2=boot(4096),boot(4096),boot(4096); R=t/((f1+f2)/2); fa=(R>1.5).mean()
  blk=np.median(x.reshape(20,-1),axis=1).max()/m; fab=np.array([np.median(b[rng.integers(0,len(b),(20,16))].reshape(20,-1),axis=1).max()/m for _ in range(2000)])
  # faults: a share of all rows replaced by unrelated rows (relL2 1.4); every row moved by an extra independent error e (adds in squares)
  sh=next(s/1000 for s in range(1,500) if np.quantile(x,min(1,.5/(1-s/1000)))>1.5*m); ex=np.sqrt(1.5**2-1)*m
  print(f'layer {l} {k}: median {m:.4f}, spread of the median 2,048 / 4,096 / 20,480 words {100*s2:.1f} / {100*s4:.1f} / {100*s20:.1f} %, largest R of 4,000 draws {R.max():.2f}, R>1.5 in {fa:.4f}; largest 1,024-word block {blk:.2f} x median (99.9% of draws below {np.quantile(fab,.999):.2f}); median limit sees wrong rows from {100*sh:.0f} % on, or an extra error of {ex:.3f} in every row; rows > 0.5: {100*(x>.5).mean():.2f} %')
