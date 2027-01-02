#!/usr/bin/env python3
"""what.py TRACE...: which part of the card costs the time? One part is made free, everything else stays."""
import sys
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import card
D=card.DEFAULT
S=[('today',{}),('lat_dram0',dict(lat_dram=1,lat_l2=1,lat_l1=1)),('arith/2',dict(valu_cost=.53,valu_gap=3)),('lds_free',dict(lat_lds=1,lds_gap=0)),('ta_free',dict(ta=.5)),('dram*4',dict(dram=2080.,l2=3800.)),('smem0',dict(lat_sm=1,lat_sm_miss=1,first=0)),('start0',dict(group_wave=0.)),('launch0',dict(launch=0.))]
print(f'{"trace":44}'+''.join(f'{n:>10}' for n,_ in S)+'   waves/simd at_once instr')
for f in sys.argv[1:]:
    r=card.Stored(f).play([p for _,p in S],4)
    print(f'{f.split("/")[-1][:43]:44}'+''.join(f'{x["us"]:10.2f}' for x in r)+f'  {r[0]["waves_simd"]:.0f} {r[0]["at_once"]:.0f} {r[0]["instr"]:.0f} stall mem {r[0]["stall_mem"]:.3g} lds {r[0]["stall_lds"]:.3g} start {r[0]["start_us"]:.2f}')
