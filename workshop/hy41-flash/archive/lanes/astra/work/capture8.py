"""Capture timing of the 768 arrival atomics on the unmodified trace8 expert pair."""
from meter import *
import subprocess,re
root=D/'atomic8'/card.VERSION;root.mkdir(exist_ok=True,parents=True)
print(card.VERSION, prefix, flush=True)
for l in (36,10,3,24,17,6,15):
 for c in (1,0,2):
  for gu in (False,True):
   what='gu' if gu else 'down'; dst=root/f'{what}-{l}-{c}.json'
   if dst.exists():continue
   with np.load(cache/f'{prefix}.{l}.{c}.npz') as r:
    ids=r['ids'];assert np.array_equal(ids,ids_for(l))
    if gu:
     name,args=guargs[c,l];w,i,u,p,_,s,stride,clamp,_,_,_,_,wt,qa=struct.unpack('<6QIf4I2Q',args)
     rng=np.random.default_rng(l+174);x=rng.standard_normal(1536).astype('f4')*.25;route=rng.uniform(.05,.4,16).astype('f4');z=zero(36864);sync=zero(1024)
     seg=[(i,ids.view('u1')),(u,x.view('u1')),(wt,route.view('u1')),(p,zero(393216)),(s,sync),(qa,z)]
    else:
     d=next(pair[3] for pair in pairs if pair[0]==l);name=f'vj_hy41_down_sl_{d}';args=ka[c,l];w,i,_,qa,p,s,out,stride,abi=struct.unpack('<7Q2I',args)
     z=np.full(6144,255,'u1');sync=zero(1536);seg=[(i,ids.view('u1')),(qa,r['q'].copy()),(p,zero(196608)),(s,sync),(out,z)]
    module=M/(name+'.hsaco');data=np.load(cache/f'{prefix}.{l}.{c}.{what}.npy',mmap_mode='r');assert data.shape==(16,stride)
    seg.extend((w+int(e)*stride,data[j]) for j,e in enumerate(ids))
    os.environ.update(SIM_TL=str(root/'launch'),SIM_TLW='0')
    t=call(module,args,768,seg,c)
    assert np.array_equal(z,r['q' if gu else 'o']) and not sync.any() and abs(t-r['a' if gu else 'b'])<.001
   isa_text=subprocess.check_output(['/opt/rocm-6.4.1/llvm/bin/llvm-objdump','-d',str(module)],text=True)
   pc={int(addr,16) for addr in re.findall(r'^\s*\w+_atomic_add\s+.*?// ([0-9A-F]+):',isa_text,re.M)}
   times=[None]*768;end=[0.]*768
   for row in open(root/'launch.768'):
    g,a,b,e=row.split();g=int(g);end[g]=float(e)
    if int(a,16) in pc:assert times[g] is None;times[g]=float(b)
   assert all(times)
   dst.write_text(json.dumps(dict(us=t,atomic=times,end=end,sync=s,name=name,version=card.VERSION)))
   print('PASS',dst.name,round(t,4),flush=True)
