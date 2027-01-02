# forecast.py : saving of idxscan per step at 1,047,920. Old = packet times of trace comb2 (card 0, 25 MHz clock), three rows = simulator x measured/simulated of 1 and 6 rows.
# New = simulator x 1.21 (new long kernels ran up to 21 % slower on the card than simulated, rows1a).
import json, collections, statistics as st, sys
W='/srv/dev/projects/ds41-iq1m/clctx/work/'; F=1.21
sim=lambda n:{k.split('@')[0].replace('vj_ds41_iq1m_',''):v['us'] for k,v in json.load(open(W+f'idx/sum_{n}.json'))['kernels'].items()}
S=collections.defaultdict(lambda:collections.defaultdict(list))
for l in open(W+'traces/comb2.p1047920.tsv'):
    f=l.rstrip('\n').split('\t')
    if f[0]=='P' and f[2]=='0' and int(f[1])>=1000: S[f[4].split('@')[0].replace('vj_ds41_iq1m_','')][int(f[5])].append((int(f[11])-int(f[10]))*.04)
def two(v):   # one and six rows of the same grid: two groups of launches
    v=sorted(v); g=max(range(1,len(v)),key=lambda i:v[i]-v[i-1]); return st.median(v[:g]),st.median(v[g:])
a1,a6=two(S['wave_score_mx4_m6'][174592]); b1,b6=two(S['wave_score_mx4_m6'][349184]); ga=st.median(S['gather'][524288]); ws=st.median(S['wave_score'][131072]); s1,s6=(st.median(S['idx_select_m6'][x]) for x in (256,1536))
out={}
for m in (1,3,6):
    s,b,l=sim(f's_{m}_174592'),sim(f's_{m}_349184'),sim(f'l_{m}_174592'); o='wave_score_mx4_m6'
    r=lambda k,x1,x6:(x1/sim(f's_1_{k}')[o]+x6/sim(f's_6_{k}')[o])/2
    A={1:a1,6:a6}.get(m,s[o]*r(174592,a1,a6)); B={1:b1,6:b6}.get(m,b[o]*r(349184,b1,b6))
    n=lambda d,k:(d[k]+d['idx_scan_pack'])*F
    scan=3*(A-n(s,'idx_scan'))+B-n(b,'idx_scan'); lists=4*(m*(ga+ws)-n(l,'idx_scan_list')); sel=4*((s1 if m==1 else s6)-l['idx_select16k']*F)
    out[m]=scan+lists+sel; print(f'{m} rows: scan old {A:.0f}/{B:.0f} new {n(s,"idx_scan"):.0f}/{n(b,"idx_scan"):.0f} saves {scan:.0f} | lists old {m*(ga+ws):.0f} new {n(l,"idx_scan_list"):.0f} saves {lists:.0f} | selection old {(s1 if m==1 else s6):.0f} new {l["idx_select16k"]*F:.0f} saves {sel:.0f} | sum {out[m]:.0f} us')
# rows 2, 4 and 5: straight lines between 1, 3 and 6. Draft mix: weights of clprefill/work/densemodel_read.py
import re
W6=eval(re.search(r'^\s*W *= *(\{[^}]*\})',open('/srv/dev/projects/ds41-iq1m/clprefill/work/densemodel_read.py').read(),re.M)[1])
f={**out,2:(out[1]+out[3])/2,4:out[3]+(out[6]-out[3])/3,5:out[3]+(out[6]-out[3])*2/3}
mix=sum(W6[m]*f[m] for m in W6)/sum(W6.values()); print('per rows',{m:round(f[m]) for m in sorted(f)},'weights',W6,f'draft mix {mix:.0f} us')
# floor: every head of the late lists needs the old order of the sum (wide spread of the scales, cpu.log second case of each)
t=re.findall(r'^l,(\d),174592: PASS.*?idx_scan_list +\d+ +1 +([\d.]+)',open(W+'idx/cpu.log').read(),re.M|re.S); slow={m:max(float(v) for k,v in t if int(k)==m) for m in (1,3,6)}
fast={m:sim(f'l_{m}_174592')['idx_scan_list'] for m in (1,3,6)}; lo={m:out[m]-4*F*(slow[m]-fast[m]) for m in (1,3,6)}; lo.update({2:(lo[1]+lo[3])/2,4:lo[3]+(lo[6]-lo[3])/3,5:lo[3]+(lo[6]-lo[3])*2/3})
mixlo=sum(W6[m]*lo[m] for m in W6)/sum(W6.values()); print('floor, all late heads in the old order',{m:round(lo[m]) for m in sorted(lo)},f'draft mix {mixlo:.0f} us')
