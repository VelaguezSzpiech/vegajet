#!/usr/bin/env python3
import os,sys,struct,json
from pathlib import Path
sys.path[:0]=['/srv/dev/projects/irongate/sim','../src/tools'];import card,isa,numpy as np,hy41_chain_score as ch
B=Path('/srv/dev-bulk/builds/hy41'); O=B/'astra2/scorev2'; O.mkdir(exist_ok=True); E=B/'draft2/eng24'; M=E/'mod';C=B/'astra/down/score';prefix='740949a40de36b6a';base=B/'astra2'/card.version()/'base'
ref=json.loads((base/'results.json').read_text());assert card.version()==ref['version']=='d6476e8ccf61'
pars=[{},dict(chan=1),dict(l2chan=1),dict(chan=1,l2chan=1),dict(chan=1,l2chan=1,lds_gap=0),dict(dram=52000.,l2=120000.),dict(first=1)]
def launch(key,path,name,args,g,b,m):
 save=str(O/(key+'.trace'));code=isa.Code(str(path)); f=card.launch(code,name,args,(g*b,1,1),(b,1,1),list(m.items()),threads=1,dry=False,par={'dram':520.},save=save)
 assert not card.soft.last[0]
 (O/(key+'.json')).write_text(json.dumps(f))
 if key.startswith(('gu1-', 'gu2-')):
  print(key,f['us'],flush=True);return f
 res=card.Stored(save).play([{'dram':520.,**p} for p in pars],threads=2);assert abs(res[0]['us']-f['us'])<.001
 print(key,*[round(x['us'],4) for x in res],*[int(f[x]) for x in ('dram_b','l2_b','l1_b','instr')],flush=True);return res
print(card.version(),pars,flush=True)
if sys.argv[1]=='qk':
 for r,l,rows,args,spans in ch.lists(B/'draft2/trips/dump.txt'):
  if r!=int(sys.argv[2]):continue
  k=f'{r}-{l}-0'
  for suffix in ('','_v2'):
   with np.load(base/(k+'.npz')) as z:m={int(a):z[a] for a in z.files}
   launch('qk'+k+suffix,M/('vj_hy41_v2_qk.hsaco' if suffix else 'vj_hy41_trips2.hsaco'),'vj_hy41_lin_qk_t'+suffix,args[0],int(rows[0][5]),512,m);assert ch.digest(m)==ref[k][1]
else:
 r=int(sys.argv[2]);gu={}
 for line in open(B/'plain/xlat/t8.dump'):
  p=line.split()
  if int(p[1])==r and p[0]=='LAUNCH' and p[3].startswith('vj_hy41_gu_s64_sl_'):gu[int(p[2])]=(p[3],bytes.fromhex(p[8]))
 for l in [24,36,3,17,6,10]:
  name,args=gu[l];w,i,u,p,_,s,stride,clamp,_,_,_,_,wt,qa=struct.unpack('<6QIf4I2Q',args)
  with np.load(C/f'{prefix}.{l}.{r}.npz') as ar:ids=ar['ids'];expected=ar['q']
  data=np.load(C/f'{prefix}.{l}.{r}.gu.npy',mmap_mode='r');assert data.shape==(16,stride)
  rng=np.random.default_rng(l+174);x=rng.standard_normal(1536).astype('f4')*.25;route=rng.uniform(.05,.4,16).astype('f4')
  for alias in ('',('_v53' if l in (17,24) else '_v52')):
   m={i:ids.view('u1'),u:x.view('u1'),wt:route.view('u1'),p:np.zeros(393216,'u1'),s:np.zeros(1024,'u1'),qa:np.zeros(36864,'u1')}
   for h,e in enumerate(ids):m[w+int(e)*stride]=data[h]
   path=M/(name.replace('hy41_',f'hy41{alias}_')+'.hsaco');launch(f'gu{r}-{l}'+alias,path,name+alias,args,768,128,m)
   assert np.array_equal(m[qa],expected) and not m[s].any()
