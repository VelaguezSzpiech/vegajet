import re
def rd(f):
    A={}
    for l in open('cards/'+f+'.log'):
        m=re.match(r'SPEC STEP (\S+) (\S+@12480) s=(\d+) rows=(\d+).*?wall=([\d.]+)ms target=([\d.]+)ms eng=([\d.]+)ms.*?eng_kb=([\d.]+).*? ram=(\d+) ram_wait=(\d+)us',l)
        if m: A.setdefault(m[1],[]).append((float(m[5]),float(m[6]),float(m[7]),float(m[8]),int(m[9]),int(m[10])))
    return A
R={f:rd(f) for f in('long_m12k','long3_m12k','long4_m12k')}
S={f+':'+a:v for f,A in R.items() for a,v in A.items() if a.startswith('plain')}
for k,v in S.items(): print(k,len(v),'sum ram',sum(x[4] for x in v))
ref=S['long4_m12k:plain']
for k,v in S.items():
    e=[i+1 for i,(a,b) in enumerate(zip(v,ref)) if a[3]!=b[3]]; r=[i+1 for i,(a,b) in enumerate(zip(v,ref)) if a[4]!=b[4]]
    print(k,'eng_kb differs at',e[:8],len(e),'| ram differs at',r[:40],len(r))
for lo,hi in((25,35),(115,125)):
    for i in range(lo,hi+1): print(i,' | '.join(f'{k.split("_")[0]+k.split(":")[1][5:]}: {v[i-1][1]:.2f} e{v[i-1][3]:.0f} r{v[i-1][4]} w{v[i-1][5]}' for k,v in S.items()))
