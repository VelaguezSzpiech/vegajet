"""Rank stage cuts of the m5n/wins raw token against floors from the sealed Iron Rule specs (HBM bandwidth, bytes)."""
import sys,re,json
sys.path.insert(0,'/srv/dev-bulk/vj-ds41-swarm/math_engine')
from engine import registry
docs,_=registry.snapshot()
hw=docs['hw/3x_mi50_gfx906.json']; md=docs['models/nemochonk_nano_tp3.json']; v=md['verified_weights']
bw=hw['min_gpu_hbm_bw_gbs']*1e3  # bytes/us
act=md['active_bytes_per_step']['M1']['total_active_per_gpu_bytes']-v['trunk_router_bf16_bytes']
print('bytes/token/card %.3f GB -> bandwidth floor %.0f us (%.0f tok/s)'%(act/1e9,act/bw,1e6/(act/bw)))
Q=34/32; L=4.0  # L: measured minimum time of any launch, us
# name, count per token, measured us (realprof.log / prof7.log), bytes, launches after the cut
D,hs,lat=3072,1376,768
S=[('L0 mixer proj+router+lat_down (merged)',28,41.2-3.7,(6144*D*Q+512*D*2+lat*D*Q),1),
 ('L0 mixer proj, dense blocks',12,28.0,6144*D*Q,1),
 ('L1 gdp step + router + quant',28,30.5,0.6e6,1),
 ('L2 mixer out + experts up',28,21.6,D*512*Q+10*hs*lat*17/32,1),
 ('L3 experts down (+attn chunk)',28,22.6,10*hs*lat*17/32,1),
 ('exchange + expert sum',28,14.0,0,1),('latent norm + write_mix',28,9.6,0,1),
 ('FFN up + lat_up (merged)',28,15.4,hs*D*Q+lat*D*Q,1),('FFN down',32,13.5,hs*D*Q,1),
 ('exchange',44,10.0,0,1),('write_mix',45,5.3,0,1),('lm head + argmax',1,340,87392*D*Q,2)]
floors=[11,14,16]; tot=0; rows=[]
for n,c,us,b,l in S:
    f=max(b/bw+L*.75,L*l); rows.append((c*(us-f),n,c,us,f)); tot+=c*us
for r in sorted(rows,reverse=True): print('%-42s x%2d  now %6.1f  floor %6.1f us  room %6.0f us/token'%(r[1],r[2],r[3],r[4],r[0]))
print('covered %.0f us/token'%tot)
