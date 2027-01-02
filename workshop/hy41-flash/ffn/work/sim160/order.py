"""order.py   all eight products at 128 rows: today's order of start against the waves with most instructions first (the paper said 23 us a token less)"""
import run,iso,sys
V=dict(model={},long_first=dict(skew=1)); T={}
for key,(k,ka,n) in run.pick('../trace128/lists/rows128all.txt').items():
    if k!='vj_hy41_pre_diag' or key[0]=='router+rd+sh_gu': continue
    b=bytes.fromhex(ka); v=[x['us'] for x in iso.sim(b,int(key[1])*int(key[2]),V)]; t=T.setdefault(key[0],[0,0]); t[0]+=n/3/128*v[0]; t[1]+=n/3/128*v[1]; print(key[0],key[1],'n',n,['%.1f'%x for x in v],flush=True)
for w,t in T.items(): print('%-16s us a token %.1f -> %.1f'%(w,*t))
print('ORDER-DONE')
