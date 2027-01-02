"""grid64.py  where the first loads of all 768 gate/up groups fall on a grid of N KB: how full the fullest place is, against an even spread (weights at the start of all groups; 64 rows x 4 B = 256 B a load)"""
import numpy as np
BB={'IQ4_XS':136,'IQ3_S':110,'IQ3_XXS':98,'IQ2_S':82,'IQ2_XXS':66}
rng=np.random.default_rng(0)
for f,bb in BB.items():
    t=64*bb; sb=16*t; st=6*sb; r=[]
    for N in(64,128,256):
        P=N*1024; tops=[];used=[]
        for _ in range(200):
            ids=np.sort(rng.choice(512,16,replace=False)); a=(ids[:,None,None,None]*st+np.arange(6)[None,:,None,None]*sb+np.arange(16)[None,None,:,None]*t+0)[...,0].ravel()
            h=np.bincount(a%P//4096,minlength=P//4096); tops.append(h.max()/(len(a)/(P//4096))); h2=np.bincount(a%P//256,minlength=P//256); used.append((h2>0).sum()/(P//256)); 
        r.append(f'{N} KB: fullest 4K block {np.mean(tops):.2f} x even, 256 B places used {np.mean(used)*100:.0f} %, fullest place {h2.max()}')
    print(f'{f:8s} expert {st//4096} x 4 KB, sb {sb/4096:.3f} x 4 KB, tile {t}',' | '.join(r))
