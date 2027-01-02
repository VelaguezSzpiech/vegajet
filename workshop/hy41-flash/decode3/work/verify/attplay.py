"""attplay.py   recorded launches of attend + gate (attrec.py) with one constant of the simulator changed at a time, against trace10 (net of 1.6 us stamp and 0.88 us gap)."""
import sys,glob,os; sys.path.insert(0,'/srv/dev/projects/irongate/sim'); import card
D='/srv/dev-bulk/builds/hy41/decode3/verify/rec/'
P=[('today',{}),('fetch 100',dict(fetch=100)),('fetch 245',dict(fetch=245)),('fetch 545',dict(fetch=545)),('L2 latency x2',dict(lat_l2=490)),('L2 misses',dict(lat_l2=545,l2_bytes=65536)),('LDS latency x2',dict(lat_lds=128)),('address unit x2',dict(ta=8)),('arith x1.3',dict(valu_cost=1.38)),('L2 half bandwidth',dict(l2=600.)),('L1 32 B',dict(l1=32.)),('dram latency x2',dict(lat_dram=1090)),('scalar latency x3',dict(lat_sm=135,lat_sm_miss=570)),('group start +',dict(group_wave=3e-3))]
T={'core-win4':24.9,'core-win3':22.1,'core-win2':18.1,'core-sp4':15.6,'core-sp3':14.5,'gate-win4':0,'gate-win3':0,'gate-win2':0}
names=[n for n in (sys.argv[1:] or [f'core-{k}-152' for k in ('win4','win3','win2','sp4','sp3')]) if os.path.exists(D+n+'.rec')]
R={n:card.Stored(D+n+'.rec').play([p for _,p in P]) for n in names}
print(f'{"":20s}'+' '.join(f'{n[5:]:>14s}' for n in names)); print(f'{"MEASURED net":20s}'+' '.join(f'{T.get(n.rsplit("-",1)[0] if n.count("-")>1 else n,0):14.1f}' for n in names))
for i,(t,_) in enumerate(P): print(f'{t:20s}'+' '.join(f'{R[n][i]["us"]:7.2f} {R[n][i]["us"]-R[n][0]["us"]:+6.2f}' for n in names),flush=True)
