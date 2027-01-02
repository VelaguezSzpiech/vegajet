# sens_val.py ATTN_HSACO   what limits vj_hy41_q8s_val, one hardware part at a time (dry)
import sys, struct
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
S=lambda i:0x100000000000+i*0x10000000000
c=isa.Code(sys.argv[1])
K=[('base',{}),('dram x10',{'dram':5600}),('lat mem low',{'lat_dram':60,'lat_l2':50,'lat_l1':40}),('scalar low',{'lat_sm':4,'lat_sm_miss':8}),('l1 x4',{'l1':256}),('alu half',{'valu_cost':.5,'valu_gap':0}),('all fast',{'dram':5600,'lat_dram':60,'lat_l2':50,'lat_l1':40,'lat_sm':4,'lat_sm_miss':8,'l1':256,'valu_cost':.5,'valu_gap':0})]
for nh in (22,11):
    n=[nh*2048,nh*32*4352,nh*1024,nh*1024]; ka=struct.pack('<4Q2I',*[S(i+1) for i in range(4)],nh,0)
    for name,p in K:
        f=card.launch(c,'vj_hy41_q8s_val',ka,(nh*4*256,1,1),(256,1,1),[(S(i+1),np.zeros(x,np.uint8)) for i,x in enumerate(n)],threads=1,par=p)
        print(f'nh {nh} {name:12s} {f["us"]:6.2f} us  dram {f["dram_b"]/1e6:.2f} MB start {f["start_us"]:.2f}',flush=True)
