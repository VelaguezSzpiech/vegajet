# Held-out miss rate when the most used experts (fit windows) sit on the cards. Real routes, layers 0-2 only, 1,280 fit and 640 test tokens.
import json
import numpy as np
D='/srv/dev-bulk/vj-ds41-swarm/s3_lanes_hi/s3_astra_hi_reap_real_saliency/real/'
rng=np.random.default_rng(0); L=[json.load(open(D+f'layer_0{i}.json')) for i in range(3)]
print('keys',list(L[0]['fit']),'tokens',L[0]['fit']['tokens'],L[0]['test']['tokens'],'sum',sum(L[0]['fit']['counts']),sum(L[0]['test']['counts']))
Q=[.66,.688,.71,.75,.80]
print('share of experts on cards',Q)
M=[]
for i,l in enumerate(L):
    f=np.array(l['fit']['counts'],float); t=np.array(l['test']['counts'],float); a=f+t
    o=np.argsort(-f,kind='stable'); m=[t[o[int(round(q*384)):]].sum()/t.sum() for q in Q]; b=[np.sort(t)[::-1][int(round(q*384)):].sum()/t.sum() for q in Q]; M.append(m)
    print(f'layer {i}: held-out miss',[f'{x:.1%}' for x in m],'best possible on the test text',[f'{x:.1%}' for x in b],'never used in fit',int((f==0).sum()))
m=np.mean(M,0); B=1794.908160
for q,x in zip(Q,m): print(f'{q:.0%} on cards = {107*q:.1f} GiB: miss {x:.1%} against {1-q:.0%} random ({(1-q)/x:.1f}x fewer) -> {B*x:.0f} MB = {B*x/32.22:.1f} ms per token at 32.22 GB/s (random {B*(1-q)/32.22:.1f})')
