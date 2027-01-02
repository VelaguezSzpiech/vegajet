"""mean.py : the scoreboard mean (mean of ms per word over the four places) from sim.log, and what reaches 10.0 ms. SIMULATED."""
import re,collections,numpy as np
L=open('sim.log').read().splitlines(); T=collections.OrderedDict(); G=collections.defaultdict(dict); pl=None; wp={}
for l in L:
    m=re.match(r'(\S+) MEASURED ([\d.]+) ms/word ([\d.]+).*factor ([\d.]+).*words ([\d.]+) ms/word',l)
    if m: pl=m[1]; T.setdefault('MEASURED today',[]).append((float(m[2]),float(m[3]))); T.setdefault('perfect knowledge of all drafted words',[]).append((float(m[5]),0)); continue
    m=re.match(r'  (.{52}) words/step ([\d.]+)  ms/step +([\d.]+)  ms/word +([\d.]+)(.*)',l)
    if m: T.setdefault(m[1].strip(),[]).append((float(m[4]),float(m[2]))+tuple(map(float,re.findall(r'exact word ([\d.]+) %.*after (\d+) words',m[5])[0] if 'exact' in m[5] else ()))); continue
    m=re.match(r'GRID (\S+) (\S+) (\d+) (\d) ([\d.]+) ([\d.]+)',l)
    if m: G[m[2],int(m[4])].setdefault(m[1],[]).append((int(m[3]),float(m[5]),float(m[6])))
print(f"{'':54s}"+' tok/s by place (p1m 744, p1m 936, pn1m 744, pn1m 936) | mean ms/word, tok/s, steps/word')
for n,v in T.items():
    a=np.mean([x[0] for x in v]); print(f"{n:54s}"+' '.join(f'{1000/x[0]:6.1f}' for x in v)+f" | {a:6.2f} {1000/a:6.1f} {100*(12.21/a-1):+5.1f} %"+(f"  {np.mean([1/x[1] for x in v]):.3f}" if v[0][1] else '')+(f"  other word {np.mean([x[2] for x in v]):.2f} %, every {100/np.mean([x[2] for x in v]):.0f} words" if len(v[0])>2 else ''))
def cross(xs,ys): 
    for i in range(len(xs)):
        if ys[i]<=10: return 0 if i==0 else xs[i-1]+(xs[i]-xs[i-1])*(ys[i-1]-10)/(ys[i-1]-ys[i])
    return None
print('\nshare of the wrong draft words that must be repaired for 10.0 ms per word: by place | on the mean')
for k,g in G.items():
    P=list(g); f=lambda v:'never' if v is None else f'{v:4.0f} %'; h=[x[0] for x in g[P[0]]]
    print(f"step gains {k[0]:6s} every step {k[1]} ms cheaper: "+' '.join(f(cross(h,[x[2] for x in g[p]])) for p in P)+' | '+f(cross(h,list(np.mean([[x[2] for x in g[p]] for p in P],0)))))
print('\nmap: tok/s at words per step x ms off every step; ms per step in brackets')
for p in G['none',0]:
    print(p)
    for i,h in enumerate((0,10,20,30,40,50,60)): r=[G['none',f][p][h//5] for f in range(5)]; print(f'  words/step {r[0][1]:.2f} (repaired {h:2d} %): '+'  '.join(f'-{f}: {1000/x[2]:5.1f} ({x[1]*x[2]:.1f})' for f,x in enumerate(r)))
