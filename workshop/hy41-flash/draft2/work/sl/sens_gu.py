# sens_gu.py   what limits gate/up of one row: one hardware part at a time (simulator, one thread, 16 different experts)
import sys, struct
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
S=lambda i:0x100000000000+i*0x010000000000
M='/srv/dev-bulk/builds/hy41/draft2/eng13/mod'; BB={23:136,21:110,18:98,22:82,16:66}
K=[('base',{}),('arith half',{'valu_cost':.5,'valu_gap':0}),('local free',{'lds_gap':0,'lat_lds':4}),('card memory x10',{'dram':5600.}),('level 2 x10',{'l2':12000.}),('latency low',{'lat_dram':60,'lat_l2':50,'lat_l1':40}),('loads start x4',{'ta':1})]
print('simulator',card.version(),flush=True)
rng=np.random.default_rng(5); ids=rng.choice(20,16,replace=False).astype(np.uint32).view(np.uint8); u=(rng.standard_normal(1536)*.5).astype(np.float32).view(np.uint8)
tot={k:0. for k,_ in K}
for g,u_,n,t in ((23,23,12,'23'),(21,21,11,'21'),(22,22,9,'22'),(16,16,5,'16'),(18,18,3,'18'),(22,18,1,'22_18')):
    st=6*512*(BB[g]+BB[u_]); w=rng.integers(0,256,20*st,dtype=np.uint8); c=isa.Code(f'{M}/vj_hy41_gu_s64_{t}.hsaco'); ka=struct.pack('<6QIf3I',*map(S,range(1,7)),st,7.,6,1,0x47554C55); r=[]
    for k,p in K:
        x=card.launch(c,f'vj_hy41_gu_s64_{t}',ka,(768*128,1,1),(128,1,1),[(S(1),w),(S(2),ids),(S(3),u),(S(4),np.zeros(393216,np.uint8)),(S(5),np.zeros(32768,np.uint8)),(S(6),np.zeros(1024,np.uint8))],threads=1,par=p,dry=False)['us']
        r.append(x); tot[k]+=n*x
    print(f'{t:6s} x{n:2d} floor {16*st/1e3/900:.2f} ',' '.join(f'{k} {x:.2f}' for (k,_),x in zip(K,r)),flush=True)
print('step',{k:round(v,1) for k,v in tot.items()})
