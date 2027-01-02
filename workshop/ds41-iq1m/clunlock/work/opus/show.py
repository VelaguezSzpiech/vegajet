import json,sys
for l in open(sys.argv[1]):
    d=json.loads(l)
    if 'groups' not in d: print(d); continue
    W=1280; print('%-34s'%d['name'],'us %.1f'%d['us'],'groups',d['groups'],'at_once %d'%d['at_once'],'/wave alu %.0f vmem %.0f instr %.0f'%(d['alu']/W,d['vmem']/W,d['instr']/W),'| lds us/CU %.1f'%(d['lds']/60/1725),'| MB dram %.1f l2 %.1f l1 %.1f'%(d['dram_b']/1e6,d['l2_b']/1e6,d['l1_b']/1e6),'| wait us/wave mem %.1f lds %.1f'%(d['stall_mem']/W/1725,d['stall_lds']/W/1725),'| vgpr',d['vgpr'],d['lds_size'])
