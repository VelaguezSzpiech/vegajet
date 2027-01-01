# forecast2.py : forecast.py plus the selection of the cuts in two launches and the new merge (idx_cut_*). Old = packet times of comb2, card 0; three rows = middle of the ratios of 1 and 6 rows.
import contextlib, io, json, collections, statistics as st, runpy
W='/srv/dev/projects/ds41-iq1m/clctx/work/'
with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path(W+'idx/forecast.py')
F=g['F']; W6=g['W6']; T=collections.defaultdict(list)
for l in open(W+'traces/comb2.p1047920.tsv'):
    f=l.rstrip('\n').split('\t')
    if f[0]=='P' and f[2]=='0' and int(f[1])>=1000: T[f[4].split('@')[0].replace('vj_ds41_iq1m_',''),int(f[5]),int(f[6])].append((int(f[11])-int(f[10]))*.04)
t=lambda n,x,y: st.median(T[n,x,y]); G=43776
def sim(m,r): return {k:v for k,v in json.load(open(W+f'idx/cut_{m}_{r}.json'))['kernels'].items()}
def s(d,n,gr=None):   # us per launch
    return next(v['us'] for k,v in d.items() if k.split('@')[0]=='vj_ds41_iq1m_'+n and (gr is None or k.endswith('@%d'%gr)))
CH=(('radix_hist_m6',4),('radix_digit_m6',4),('radix_count_m6',1),('radix_emit_m6',1))
now={m:sum(t(n,256 if 'digit' in n else G,m)*k for n,k in CH)+t('cut_pack',256*m,1) for m in (1,6)}; mg={m:(t('cut_merge',256*m,1),t('cut_merge',256*m,2)) for m in (1,6)}
osim={m:(lambda d:sum(s(d,n)*k for n,k in CH)+s(d,'cut_pack'))(sim(m,2)) for m in (1,3,6)}
now[3]=osim[3]*(now[1]/osim[1]+now[6]/osim[6])/2; mg[3]=tuple((mg[1][i]+mg[6][i])/2 for i in (0,1))
cut={}; new={}
for m in (1,3,6):
    a,b=sim(m,2),sim(m,1); new[m]=(s(a,'idx_cut_keep')+s(a,'idx_cut_pack'),s(a,'idx_cut_merge'),s(b,'idx_cut_merge'))
    cut[m]=3*(now[m]-F*new[m][0]+mg[m][0]-F*new[m][1])+mg[m][1]-F*new[m][2]
    print(f'{m} rows: selection of a cut old {now[m]:.0f} new {F*new[m][0]:.0f} | merge old {mg[m][0]:.0f} / layer 20 {mg[m][1]:.0f} new {F*new[m][1]:.0f} / {F*new[m][2]:.0f} | saves {cut[m]:.0f} us per step')
def full(d):
    f={m:d[m]+cut[m] for m in (1,3,6)}; f.update({2:(f[1]+f[3])/2,4:f[3]+(f[6]-f[3])/3,5:f[3]+(f[6]-f[3])*2/3}); return f,sum(W6[m]*f[m] for m in W6)/sum(W6.values())
f,mix=full(g['out']); lo,mixlo=full(g['lo'])
print('all of idxscan',{m:round(f[m]) for m in sorted(f)},f'draft mix {mix:.0f}'); print('floor',{m:round(lo[m]) for m in sorted(lo)},f'draft mix {mixlo:.0f}')
