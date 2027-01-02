#!/usr/bin/env python3
"""engine_vs_ref.py LOG CASE REF.npz TOKENS.npy   Drafts of the engine (DRAFT lines) against the exact reference at the same anchors, slot by slot. Only anchors whose whole text before is equal."""
import re,sys,numpy as np
log,case,ref,tk=sys.argv[1:5]; r=np.load(ref); tok=np.load(tk).astype(int); idx={int(a):i for i,a in enumerate(r['anchors'])}
L=[(int(m[1]),int(m[2]),[(int(x.split(':')[0]),float(x.split(':')[1])) for x in m[3].split(',')]) for m in re.finditer(rf'^DRAFT case={case} a=(\d+) bonus=(\d+) .* d=(.*)$',open(log).read(),re.M)]
n=0; same=np.zeros(3,int); dc=[[],[],[]]; ae=np.zeros(3); ar=np.zeros(3)
for a,b,d in L:
    if a>=len(tok) or tok[a]!=b: print(f'text differs from position {a}: engine {b}, reference {tok[a] if a<len(tok) else None}'); break
    if a not in idx: continue
    i=idx[a]; n+=1; ce=cr=True
    for s in range(3):
        ok=d[s][0]==r['tokens'][i,s]; same[s]+=ok; dc[s].append(abs(d[s][1]-r['conf'][i,s]))
        ce&=d[s][0]==r['truth'][i,s]; cr&=r['tokens'][i,s]==r['truth'][i,s]; ae[s]+=ce; ar[s]+=cr
    if n<=2 or any(d[s][0]!=r["tokens"][i,s] for s in range(3)): print(a,'engine',d,'reference',[(int(r['tokens'][i,s]),round(float(r['conf'][i,s]),4)) for s in range(3)])
print(f'{case}: {n} equal anchors; same token per slot',same.tolist(),'median |confidence difference|',[round(float(np.median(x)),5) for x in dc],'max',[round(float(max(x)),5) for x in dc]) if n else print('no equal anchors')
if n: print('accepted share, engine',(ae/n).round(3).tolist(),'reference',(ar/n).round(3).tolist())
