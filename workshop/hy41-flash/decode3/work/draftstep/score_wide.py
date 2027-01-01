# score_wide.py   bound_stop against bound_wide: stock simulator and hy41_score_v2, one launch with synthetic inputs of the real shape, same bits required
import sys,os,struct,numpy as np
sys.path.insert(0,'/srv/dev/projects/irongate/sim'); sys.path.insert(0,'/srv/dev-bulk/builds/hy41/decode3/w-early/tools')
import hy41_score_v2 as v2, card, isa
mod=sys.argv[1] if len(sys.argv)>1 else '/srv/dev-bulk/builds/hy41/decode3/dsite/mod/vj_hy41_draft_skip.hsaco'
rows=40320; tiles=rows//64; HT=int(open('/srv/dev/projects/hy41-flash/decode3/work/draftstep/headtile.txt').read())
rng=np.random.default_rng(3); print('simulator',card.VERSION)
A=dict(q=0x100000000000,a=0x110000000000,out=0x120000000000,low=0x130000000000,x=0x140000000000,c=0x150000000000,hi=0x160000000000,thr=0x170000000000,w=0x180000000000,b=0x190000000000,cf=0x1a0000000000,st=0x1b0000000000,pk=0x1c0000000000)
q=np.zeros(tiles*HT,'u1').view('f4'); q[:]=1e-3
out=((rng.integers(0,1<<16,(rows,128),'u4')&0x807f)|0x3c00).astype('u2')
D=dict(q=q,a=rng.standard_normal(rows).astype('f4'),out=out,low=rng.standard_normal(256).astype('f4'),x=rng.standard_normal(6144).astype('f4')[:3072 if False else 6144],w=(rng.standard_normal(8192)*.01).astype('f4'),b=np.zeros(16,'f4'))
def run(name,wg,ref=None):
    o=dict(c=np.zeros(rows,'f4'),hi=np.zeros(rows,'f4'),thr=np.zeros(256,'f4'),cf=np.zeros(16,'f4'),st=np.zeros(64,'u4'),pk=np.zeros(16,'u4'))
    ka=struct.pack('<8Q2I',A['q'],A['a'],A['out'],A['low'],A['x'],A['c'],A['hi'],A['thr'],rows,0)+struct.pack('<5Q',A['w'],A['b'],A['x'],A['low'],A['cf'])+struct.pack('<2QfI',A['st'],A['pk'],.8,0)
    assert len(ka)==136
    code=isa.Code(mod); n=(rows+255)//256+1
    r=v2.launch(code,name,ka,(n*wg,1,1),(wg,1,1),[(A[k],v.reshape(-1).view('u1')) for k,v in {**D,**o}.items()],threads=1,par={'dram':520.},dry=False,**({'reference':ref} if ref else {}))
    return r,o
a,oa=run('vj_hy41_draft_bound_stop',256); b,ob=run('vj_hy41_draft_bound_wide',256,a)
for k in oa: assert np.array_equal(oa[k].view('u1'),ob[k].view('u1')),k
print('bits equal, nonzero',int((oa['c']!=0).sum()),'stop',oa['st'][0],'conf',oa['cf'][0])
print('stock us %.2f -> %.2f, v2 score of the wide form %.2f (%.2f)'%(a['us'],b['v2']['times']['stock'],b['us'],b['us']-a['us'])); print({k:round(v,2) for k,v in a['v2']['times'].items()}); print({k:round(v,2) for k,v in b['v2']['times'].items()}); print('warnings',a.get('warnings'),b.get('warnings'))

print('KEYS',{k:(v if not hasattr(v,'__len__') or len(str(v))<200 else '..') for k,v in a.items()})
print('KEYS',{k:(v if not hasattr(v,'__len__') or len(str(v))<200 else '..') for k,v in b.items()})
