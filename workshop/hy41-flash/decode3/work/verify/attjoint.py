"""attcold.py   private copy of the simulator: a wave that meets a line of code on its way waits for it too; recorded launches of attend + gate (attrec.py) with one constant of the simulator changed at a time, against trace10 (net of 1.6 us stamp and 0.88 us gap)."""
import sys,glob,os; sys.path.insert(0,'/srv/dev-bulk/builds/hy41/decode3/simcold'); import card
D='/srv/dev-bulk/builds/hy41/decode3/verify/rec/'
C=dict(fetch=114)   # 5.28 us / 80 lines of split_pick2's choice (MEASURED, split NOTES 05:46): 114 cycles a line from card memory
P=[('today',{})]+[(t,dict(C,**p)) for t,p in (('cold code 114',{}),('+vm_gap 16',dict(vm_gap=16)),('+vm_gap 32',dict(vm_gap=32)),('+ta 8',dict(ta=8)),('+ta 12',dict(ta=12)),('+ta 16',dict(ta=16)),('+lat_l1/l2 x1.5',dict(lat_l1=218,lat_l2=368)),('+lat_l1/l2 x2',dict(lat_l1=290,lat_l2=490)),('+l2 half',dict(l2=600.)),('+l1 32',dict(l1=32.)),('+arith 1.5',dict(valu_cost=1.59)),('+lds_gap 16',dict(lds_gap=16)),('+lds lat x2',dict(lat_lds=128)),('+KV not in L2',dict(l2_bytes=65536)))]
T={'core-win4':24.9,'core-win3':22.1,'core-win2':18.1,'core-sp4':15.6,'core-sp3':14.5,'gate-win4':0,'gate-win3':0,'gate-win2':0}
names=[n for n in (sys.argv[1:] or [f'core-{k}-152' for k in ('win4','win3','win2','sp4','sp3')]) if os.path.exists(D+n+'.rec')]
R={n:card.Stored(D+n+'.rec').play([p for _,p in P]) for n in names}
print(f'{"":20s}'+' '.join(f'{n[5:]:>14s}' for n in names)); print(f'{"MEASURED net":20s}'+' '.join(f'{T.get(n.rsplit("-",1)[0] if n.count("-")>1 else n,0):14.1f}' for n in names))
for i,(t,_) in enumerate(P): print(f'{t:20s}'+' '.join(f'{R[n][i]["us"]:7.2f} {R[n][i]["us"]-R[n][0]["us"]:+6.2f}' for n in names),flush=True)
