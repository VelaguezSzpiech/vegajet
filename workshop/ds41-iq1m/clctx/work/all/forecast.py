"""forecast.py : whole model, everything off against csarows + dense p8 + idxscan/idxcut, 1 to 6 rows at 262,064 and 1,047,856, from the MEASURED parts. DERIVED: the parts are added.
The order of adding is the order in which they were measured: p8 without the others (dmodel*), csarows alone (rows3b, rows3c) or on top of p8 (hill2, hill3), idxscan on top of csarows (idx1b).
central = mean over the runs of a part; low = smallest of its runs, and never less than a second value named below. idxscan at 256K has no whole-model run: one-card times of idx1e / idx1d."""
import re,statistics as st
P='/srv/dev/projects/ds41-iq1m/'; W={2:9,3:20,4:12,5:8,6:4}; M=range(1,7); BIG,MID=1047856,262064
def T(f):
    t=open(P+f,errors='replace').read(); return {(int(m),int(p),int(a)):float(v) for m,p,a,v in re.findall(r'MEASURED ARM m=(\d+) pos=(\d+) arm=(\d+) .*?median=([\d.]+)',t)}
L={n:T(f) for n,f in dict(rows3b='clctx/work/cards/rows3b.log',rows3c='clctx/work/cards/rows3c.log',idx1b='clctx/work/cards/idx1b.log',dmodel1='clprefill/work/cards/dmodel1.log',dmodel2='clprefill/work/cards/dmodel2.log',
   dmodel256='clprefill/work/cards/dmodel256.log',hill2='astra2/work/cards/hill2.log',hill3='astra2/work/cards/hill3.log').items()}
d=lambda n,m,p: L[n][m,p,0]-L[n][m,p,1] if (m,p,1) in L[n] else None
def part(runs,m,p): v=[x for x in (d(n,m,p) for n in runs) if x is not None]; return v
def probe(f,key):   # last column of the one-card lines
    v=[float(x) for x in re.findall(r'MEASURED us per pass '+re.escape(key)+r'.*?saved ([\d.]+)',open(P+'clctx/work/cards/'+f).read())]; assert v,(f,key); return v
# idxscan at 262,064: late lists (4 layers) as at 1M; layers 2, 8, 14, 20 have a quarter of the keys: scan saving x 1/4, cut selection x 1/4 (launch overhead of the nine launches that go away not counted)
def mid(m,late):
    ll={k:probe('idx1e.log',f'l,{k},174592')[late] for k in (1,3,6)}; line=lambda v:{1:v[1],2:(v[1]+v[3])/2,3:v[3],4:v[3]+(v[6]-v[3])/3,5:v[3]+(v[6]-v[3])*2/3,6:v[6]}
    x=4*line(ll)[m]
    s=line({k:probe('idx1e.log',f's,{k},174592')[0] for k in (1,3,6)})[m]   # per plane of 174,592 keys; layer 20 has two planes
    if m in (2,3): x+=2*s/4                                                  # launch list at 262,064: only layer 20 is split at two and three rows
    if m>=4: x+=(3+2)*s/4+(0 if late else line({k:probe('idx1d.log',f'{k},523928,2,0')[0] for k in (1,3,6)})[m]/4)
    return x/1000
def forecast(p):
    off,cen,low,parts={},{},{},{}
    for m in M:
        if p==BIG:
            o=[L[n][m,p,0] for n in ('rows3b','dmodel1','dmodel2') if (m,p,0) in L[n]]; a=part(('dmodel1','dmodel2'),m,p); c=part(('hill2','hill3') if m<6 else ('rows3b',),m,p) if m>1 else [0.]; i=part(('idx1b',),m,p); il=min(i[0],{1:.88,2:1.01,3:1.14,4:1.32,5:1.50,6:1.69}[m]) # floor of forecast2.py
        else:
            o=[L[n][m,p,0] for n in ('rows3c','dmodel256')]; a=part(('dmodel256',),m,p); c=part(('rows3c',),m,p) if m>1 else [0.]; i=[mid(m,0)]; il=mid(m,1)
            if m>1: a=[min(a[0],st.mean(part(('dmodel1','dmodel2'),m,BIG)))] # 1.59 ms at two rows is noise (25 % quantiles 2.2 apart)
        parts[m]=(st.mean(a),st.mean(c),i[0]); off[m]=st.mean(o); cen[m]=sum(parts[m]); low[m]=min(a)+min(c)+il
    return off,cen,low,parts
mix=lambda v:sum(W[m]*v[m] for m in W)/sum(W.values())
if __name__=='__main__':
    for p in (MID,BIG):
        off,cen,low,parts=forecast(p); print(f'position {p}, ms: rows | off (mean of the runs) | p8 + csarows + idxscan | saved, low | on')
        for m in M: print(f'  {m} | {off[m]:.2f} | {parts[m][0]:.2f} + {parts[m][1]:.2f} + {parts[m][2]:.2f} | {cen[m]:.2f}, {low[m]:.2f} | {off[m]-cen[m]:.2f}')
        print(f'  draft mix | {mix(off):.2f} | saved {mix(cen):.2f}, low {mix(low):.2f} | on {mix(off)-mix(cen):.2f}; plain {1000/off[1]:.1f} -> {1000/(off[1]-cen[1]):.1f} tok/s')
        # draft loop: steps of the last prose run at 12K (44/6/25/8/3/6 passes with 1 to 6 rows, 191 words, 11.404 ms a word); everything that is no model pass (draft model, RAM waits) stays as there
        S={1:44,2:6,3:25,4:8,5:3,6:6}; o12={m:L['dmodel2'][m,1200,0] for m in M}; rest=191*11.404-sum(S[m]*o12[m] for m in M)
        t=lambda v:191000/(rest+sum(S[m]*v[m] for m in M)); print(f'  draft loop with the acceptance of 12K prose (rest {rest/sum(S.values()):.2f} ms a step): {t(off):.1f} -> {t({m:off[m]-cen[m] for m in M}):.1f} tok/s, low {t({m:off[m]-low[m] for m in M}):.1f}')
