"""Down-only screening: real weights at real launch addresses, varied deterministic ids and qa."""
import os,sys,pathlib,struct,collections,re
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'src/tools'),'/srv/dev/projects/irongate/sim']
import card,isa
from hy41_ahead_sim import directory
exec((R/'src/tools/hy41_down_sl_sim.py').read_text().split('PAIRS =')[0])
D=pathlib.Path('/srv/dev-bulk/builds/hy41/astra/down');B=D.parents[1];M=B/'draft2/eng18/mod';ka={}; ranges=collections.defaultdict(list)
for line in open(B/'plain/xlat/t8.dump'):
 a=line.split(); c=int(a[1]);
 if a[0]=='MEM':ranges[c].append(tuple(map(int,a[2:4])))
 elif a[3].startswith('vj_hy41_down_sl_'):ka[c,int(a[2])]=bytes.fromhex(a[8])
model,base,T=directory();print('simulator',card.VERSION,flush=True)
def data(me,l,fmt,seed):
 rng=np.random.default_rng(seed);args=ka[me,l];w,ids,_,qa,part,sync,out,stride,abi=struct.unpack('<7Q2I',args); assert stride==48*64*BB[fmt] and abi==0x534c3634
 for addr,n in [(w,512*stride),(ids,64),(qa,36864),(part,196608),(sync,1536),(out,6144)]: assert any(a<=addr and addr+n<=a+z for a,z in ranges[me]),(hex(addr),n)
 dims,ft,off=T[f'blk.{l}.ffn_down_exps.weight'];assert dims==(1536,1536,512,1) and ft==fmt,(dims,ft)
 chosen=rng.choice(512,16,replace=False).astype('u4');buf=[(ids,chosen.view('u1'))]
 for e in chosen:
  raw=np.frombuffer(model,'u1',stride*3,base+off+int(e)*stride*3).reshape(1536,6,-1)[:,me*2:me*2+2,:]
  buf.append((w+int(e)*stride,pack_down_expert(raw,fmt)))
 q=np.zeros((64,576),'u1'); a=rng.standard_normal((64,128)).astype('f4')*.05
 q[:,:256]=a.astype('f2').view('u1');q[:,256:512]=((a-a.astype('f2'))*1024).astype('f2').view('u1');q[:,512:544].view('f4')[:]=1
 buf.extend([(qa,q.ravel()),(part,np.zeros(196608,'u1')),(sync,np.zeros(1536,'u1')),(out,np.full(6144,255,'u1'))]);return args,buf

def run(me,l,fmt,seed,spec):
 args,buf=data(me,l,fmt,seed);ref=None; res=[]
 for n in ['base']+spec:
  name=f'vj_hy41_down_sl_{fmt}' if n=='base' else f'vj_hy41_dp{n}_{fmt}'; file=M/(name+'.hsaco') if n=='base' else D/(name[8:]+'.hsaco'); code=isa.Code(str(file));ng=768 if n=='base' else int(n.split('_')[0]);nt=98304//ng
  seg=buf[:-3]+[(p,z.copy()) for p,z in buf[-3:]];tl=str(D/(n+'_'+str(fmt)+'.tl'));os.environ.update(SIM_TL=tl,SIM_TLW='0');par={'dram':520.,'fetch':int(os.getenv('FETCH','0'))}
  result=card.launch(code,name,args,(98304,1,1),(nt,1,1),seg,threads=1,par=par,dry=False)
  assert not card.soft.last[0] and not seg[-2][1].any() and not result.get('warnings'),(card.soft.last,result.get('warnings'))
  actual=seg[-1][1];assert np.isfinite(actual.view('f4')).all() and actual.any()
  if ref is None:ref=actual.copy()
  diff=(actual!=ref).sum(); assert not diff,(n,fmt,diff)
  steps=collections.defaultdict(list)
  for line in open(tl+'.'+str(ng)):
   a=line.split();steps[int(a[0])].append(float(a[3])/1725)
  ends=sorted(v[-1] for v in steps.values()); assert len(ends)==ng
  res.append(result['us']);print(f'{me} L{l} fmt {fmt} {n} us {res[-1]:.3f} vgpr {result["vgpr"]} cap {result["at_once"]*60:g} L2 {result["l2_b"]/1e6:.2f} last50/90/100 {ends[ng//2]:.2f}/{ends[ng*9//10]:.2f}/{ends[-1]:.2f} diff {diff}',flush=True)
 return np.array(res)
if __name__=='__main__':
 for me in map(int,os.getenv('CARDS','0').split(',')):
  for seed in map(int,os.getenv('SEEDS','3').split(',')):
   spec=sys.argv[1:];total=sum(k*run(me,l,fmt,seed,spec) for fmt,l,k in [(23,30,23),(21,14,11),(18,4,7)])
   print('SIMULATED step',total,'delta',total-total[0],flush=True)
 print('PASS')
