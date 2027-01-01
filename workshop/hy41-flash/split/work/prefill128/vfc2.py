# vfc2.py   saving of the weighted latents at 64 rows by position, us a token; written BEFORE the load over 0 to 1919
import numpy as np
R=[[float(x) for x in l.split()[1:]] for l in open('/srv/dev/projects/hy41-flash/split/work/prefill128/vfc.log') if l.startswith('R ')]
ch=lambda s,n=64: len({(i*s//256)%16 for i in range(n)}); D={0:[],1:[]}
for sp,pos,kt,t,kn,n in R:
    nh=11 if sp else 22; mb=nh*512*256/1e6; pt=0 if kt==1 else mb*kt*16/ch(int(kt)*128); D[int(sp)].append((pos,t,n,t+4.18*pt+20,n+4.18*mb*kn+20,pt,mb*kn))
def at(sp,c,p): a=np.array(D[sp]); return np.interp(p,a[:,0],a[:,c])
# second reading, only to show the spread: the time above the simulator as measured in one-card launches (today: window 0 at pos 0 to 50 at 512, sparse 10 at 0 to 219 at 1984; new: 40 + 0.65 a MB, fitted to three points)
def meas(sp,p,new): 
    if new: return at(sp,2,p)+min(40,10+30*p/512)+0.65*at(sp,6,p)
    return at(sp,1,p)+(np.interp(p,[0,1984],[10,219]) if sp else np.interp(p,[0,512],[10,50]))
for end in (384,1920):
    ps=np.arange(0,end,64); f=np.mean([30*(at(0,3,p)-at(0,4,p))+12*(at(1,3,p)-at(1,4,p)) for p in ps])/64; s=np.mean([30*(at(0,1,p)-at(0,2,p))+12*(at(1,1,p)-at(1,2,p)) for p in ps])/64; m=np.mean([30*(meas(0,p,0)-meas(0,p,1))+12*(meas(1,p,0)-meas(1,p,1)) for p in ps])/64
    w=np.mean([30*(meas(0,p,0)-meas(0,p,1)) for p in ps])/64
    print(f'positions 0 to {end-1}: card formula {f:.1f}, simulator alone {s:.1f}, by one-card measurements {m:.1f} (window {w:.1f}, sparse {m-w:.1f})'+(' | MEASURED whole engine 19 / 20' if end==384 else ''))
