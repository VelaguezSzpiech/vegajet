# sens.py LIN_HSACO   what limits vj_hy41_lin_qk (nh 22): one hardware part at a time, dry launch
import sys, struct
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
S=lambda i:0x100000000000+i*0x10000000000
nh=22; n=[nh*64*4352,nh*24*4352,4160,256,nh*6400,2304,2048,1024*1152]
c=isa.Code(sys.argv[1]); ka=struct.pack('<11Q4I',*[S(i+1) for i in range(8)],0,0,0,nh,200,0,0)
K=[('base',{}),('lds free',{'lds_gap':0,'lat_lds':4}),('dram x10',{'dram':5600}),('l2 x10',{'l2':12000}),('l1 x4',{'l1':256}),('ta 1',{'ta':1}),('lat mem low',{'lat_dram':60,'lat_l2':50,'lat_l1':40}),('scalar low',{'lat_sm':4,'lat_sm_miss':8}),('alu half',{'valu_cost':.5,'valu_gap':0})]
print({k:card.DEFAULT[k] for k in card.DEFAULT},flush=True)
for name,p in K:
    f=card.launch(c,'vj_hy41_lin_qk',ka,(89*512,1,1),(512,1,1),[(S(i+1),np.zeros(x,np.uint8)) for i,x in enumerate(n)],threads=1,par=p)
    print(f'{name:12s} {f["us"]:6.2f} us ', {k:round(f[k],2) for k in ('alu','start_us','at_once','waves_simd','stall_mem','stall_lds','ta','tlb_miss')},flush=True)
