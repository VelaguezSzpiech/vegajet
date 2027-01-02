import sys,time,struct
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import isa,card
c=isa.Code('/srv/dev/projects/ds41-iq1m/dsmoe/work/p2.hsaco')
W,X,Y=0x100000000000,0x200000000000,0x300000000000
def dense(rows,cols,groups,gx):
    return struct.pack('<QQQ',W,X,Y)+struct.pack('<8I',rows,cols,1,groups,cols*groups,rows*groups,(gx<<8)|2,0x444E5331)
gu=struct.pack('<QQQQ',W,W+0x10000000,X,Y)+struct.pack('<5IfII',768,5120,1,5120,768,7.,0x444E5331,0x80000000|120)
for name,n,ka,loc,g2,us in (
  ('dense_q5k_row1_p2_f32','oa',dense(1024,4096,3,80),256,(80,3),17.56),('dense_q5k_row1_p2_f32','ob',dense(5120,3072,1,240),192,(240,1),20.02),
  ('dense_q5k_row1_p2_f32','sd',dense(5120,768,1,240),192,(240,1),7.82),('dense_q5k_gu_row1_p2_f32','gu',gu,320,(120,1),14.62),('dense_q8_0_row1_p2_f32','q8',dense(1792,5120,1,120),320,(120,1),16.06)):
    t=time.time(); r=card.launch(c,'vj_ds41_iq1m_'+name,ka,(g2[0]*loc,g2[1],1),(loc,1,1),save='/srv/dev-bulk/irongate/traces/p2/'+n+'.trc')
    print(f"{n}: forecast {r['us']:.2f} measured {us} ratio {r['us']/us:.2f} dramMB {r['dram_b']/1e6:.1f} instr {r['instr']:.0f} alu/cu {r['alu']/60:.0f} once {r['at_once']} {time.time()-t:.2f}s")
