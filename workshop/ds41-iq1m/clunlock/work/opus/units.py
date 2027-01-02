import json,sys
# us per unit and compute unit from a simulator output file
for l in open(sys.argv[1]):
    d=json.loads(l)
    if 'groups' not in d: print(d); continue
    print('%-40s us %.1f groups %d vgpr %d lds %d | per unit us: address %.1f local %.1f alu %.1f | vmem %d instr %.2fM MB dram %.1f l2 %.1f l1 %.1f at_once %.1f'%(d['name'],d['us'],d['groups'],d['vgpr'],d['lds_size'],d['ta']/60/1725,d['lds']/60/1725,d['alu']*4*1.06/240/1725,d['vmem'],d['instr']/1e6,d['dram_b']/1e6,d['l2_b']/1e6,d['l1_b']/1e6,d['at_once']))
