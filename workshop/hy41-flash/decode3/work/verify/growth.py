"""growth.py [CASE]   trace9: us a pass of every part at 1..4 rows (net of 2.48 a launch, slowest card), growth 2->4 and 1->4, growth of the floor by bytes (842 GB/s) and of the simulation (sheet.py)."""
import re,sys,collections,sheet
case=sys.argv[1] if len(sys.argv)>1 else 'code'; P=collections.defaultdict(lambda: collections.defaultdict(lambda:[0.,0.,0.,0]))
for l in open(sheet.C+'trace9.log',errors='replace'):
    m=re.match(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+)(?: rows=(\d) entry=\d+ case=(\w+))?',l)
    if m and (not m[6] or m[7]==case):
        v=P[int(m[6] or 1)][m[2]]; v[int(m[3])]+=float(m[4])-2.48*int(m[5]); v[3]+=int(m[5]) if m[3]=='0' else 0
import importlib.util
src=open('sheet9.py').read(); i=src.index('grp='); g={}; exec(src[i:src.index('\nout={}')],g); grp=g['grp']
T={k:sheet.rows(k) for k in (2,3,4)}
def merge(p):
    p=dict(p); a,b=p.pop('site_attn',None),p.pop('site_ffn',None)
    if a and b: p['sites']=[x+y for x,y in zip(a,b)]
    return p
P={k:merge(v) for k,v in P.items()}; W={2:25/97,3:20/97,4:34/97}
def fl(n,k,what):
    o=[T[k][x] for x in grp.get(n,[]) if x in T[k]]
    if not o: return None
    return sum(c*mb for c,mb,*_ in o)*1e3/sheet.W if what=='f' else sum(c*max(u or 0 for u in us) for c,mb,us,_ in o)
print('part, us a pass at 1 2 3 4 rows | growth 2->4 | bytes 2->4 | not bytes | simulated 2->4 | above sheet simulation 2/3/4'); S=0
for n,v in sorted(P[4].items(),key=lambda x:-max(x[1][:3])):
    t={k:max(P[k][n][:3]) if n in P[k] else float('nan') for k in (1,2,3,4)}; d=t[4]-t[2]; f=[fl(n,k,'f') for k in (2,4)]; s=[fl(n,k,'s') for k in (2,3,4)]
    print(f'{n:25s} {t[1]:6.0f} {t[2]:6.0f} {t[3]:6.0f} {t[4]:6.0f} | {d:5.0f} |',f'{f[1]-f[0]:5.0f} | {d-f[1]+f[0]:5.0f} | {s[2]-s[0]:5.0f} | '+' '.join(f'{t[k]-x:5.0f}' for k,x in zip((2,3,4),s)) if f[0] is not None else '   -')
print('\na ROUND (mix of 2/3/4 rows): growth over 2 rows | bytes | simulated growth | above the simulation, all rows')
for n,v in sorted(P[4].items(),key=lambda x:-max(x[1][:3]))[:13]:
    t={k:max(P[k][n][:3]) for k in (2,3,4)}; r=[]
    for q in 'fs':
        x={k:fl(n,k,q) for k in (2,3,4)}
        r.append((sum(W[k]*(x[k]-x[2]) for k in W),sum(W[k]*(t[k]-x[k]) for k in W)) if x[2] is not None else (0,0))
    print(f'{n:25s} {sum(W[k]*(t[k]-t[2]) for k in W):5.0f} | {r[0][0]:5.0f} | {r[1][0]:5.0f} | {r[1][1]:5.0f} | gap to bytes {r[0][1]:5.0f}')
