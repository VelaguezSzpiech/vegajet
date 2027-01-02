"""One card at a time; meter 7 format pairs on all 3 ranks, preserving the worst fixed rank."""
import contextlib,sys,os,hashlib,time,json
with contextlib.redirect_stdout(sys.stderr):
 from down import np,card,isa,D,B,M,T,ka,model,base,BB,ranges,struct,pack_gu_expert,pack_down_expert
pairs=[(3,16,16,18,5),(6,22,22,18,2),(10,22,22,21,7),(15,22,18,21,1),(17,18,18,21,3),(24,21,21,23,11),(36,23,23,23,12)]
guargs={}
for line in open(B/'plain/xlat/t8.dump'):
 a=line.split()
 if a[0]=='LAUNCH' and a[3].startswith('vj_hy41_gu_s64_sl_'):guargs[int(a[1]),int(a[2])]=(a[3],bytes.fromhex(a[8]))
cache=D/'score';cache.mkdir(exist_ok=True)
def ids_for(l):
 path=B/'ffn/rows'/f'gu{l}.bin'
 if not path.exists():path=B/'ffn/rows'/f'gu{10 if l==6 else 17}.bin'
 with path.open('rb') as f:
  assert f.read(4)==b'ROWS';_,_,n=struct.unpack('<III',f.read(12));names=[(f.read(16).strip(b'\0'),struct.unpack('<Q',f.read(8))[0]) for _ in range(n)];assert names[0]==(b'ids',256);ids=np.frombuffer(f.read(64),'u4').copy()
 assert len(set(ids))==16 and ids.max()<512;return ids

def raw(l,k,fmt,e):
 dims,f,off=T[f'blk.{l}.ffn_{k}_exps.weight'];assert dims==(1536,1536,512,1) and fmt==f
 z=1536*6*BB[f];return np.frombuffer(model,'u1',z,base+off+int(e)*z).reshape(1536,6,-1)
def call(module,args,n,mem,c):
 code=isa.Code(str(module)); assert len(code.kd)==1
 for addr,data in mem:
  assert any(a<=addr and addr+data.nbytes<=a+z for a,z in ranges[c]),(c,hex(addr),data.nbytes)
 f=card.launch(code,next(iter(code.kd)),args,(98304,1,1),(98304//n,1,1),mem,threads=1,par={'dram':520.},dry=False)
 assert not f.get('warnings') and not card.soft.last[0] and f['at_once']>=1
 return f['us']
zero=lambda n:np.zeros(n,'u1')
def gate(c,l,gf,uf,ids):
 name,args=guargs[c,l];w,i,u,p,_,s,stride,clamp,_,_,_,_,wt,qa=struct.unpack('<6QIf4I2Q',args)
 rng=np.random.default_rng(l+174);x=rng.standard_normal(1536).astype('f4')*.25;route=rng.uniform(.05,.4,16).astype('f4');z=zero(36864);sync=zero(1024)
 mem=[(i,ids.view('u1')),(u,x.view('u1')),(wt,route.view('u1')),(p,zero(393216)),(s,sync),(qa,z)]
 for e in ids:
  g,a=[raw(l,k,f,e)[c*512:(c+1)*512] for k,f in [('gate',gf),('up',uf)]];packed=pack_gu_expert(g,a,gf,uf);assert len(packed)==stride;mem.append((w+int(e)*stride,packed))
 us=call(M/(name+'.hsaco'),args,768,mem,c);assert z.any() and not sync.any();return us,z

def down(c,l,fmt,ids,q,v):
 args=ka[c,l];w,i,_,qa,part,sync,out,stride,abi=struct.unpack('<7Q2I',args); assert abi==0x534c3634 and stride==48*64*BB[fmt]
 f=M/f'vj_hy41_down_sl_{fmt}.hsaco' if v=='ref' else D/f'dp{v}_{fmt}.hsaco';n=768 if v=='ref' else int(v.split('_')[0]);o=np.full(6144,255,'u1');s=zero(1536)
 mem=[(i,ids.view('u1')),(qa,q.copy()),(part,zero(196608)),(sync,s),(out,o)]
 for e in ids:mem.append((w+int(e)*stride,pack_down_expert(raw(l,'down',fmt,e)[:,c*2:c*2+2],fmt)))
 t=call(f,args,n,mem,c); assert not s.any() and np.isfinite(o.view('f4')).all() and o.any();return t,o

def key():
 h=hashlib.sha256(card.VERSION.encode());h.update(open(__file__,'rb').read());h.update(open('down.py','rb').read());h.update((M/'SHA256SUMS').read_bytes());h.update((B/'plain/xlat/t8.dump').read_bytes());return h.hexdigest()[:16]

def score(v):
 ref=np.zeros((3,2));cand=np.zeros_like(ref);prefix=key();print('SIMULATED',card.VERSION,'dram=520',v,file=sys.stderr,flush=True)
 for l,g,u,d,k in pairs:
  ids=ids_for(l)
  for c in range(3):
   path=cache/f'{prefix}.{l}.{c}.npz'
   if not path.exists():
    a,q=gate(c,l,g,u,ids);b,o=down(c,l,d,ids,q,'ref');tmp=path.with_suffix('.tmp.npz');np.savez(tmp,a=a,q=q,b=b,o=o,ids=ids);tmp.replace(path)
   with np.load(path) as r:
    assert np.array_equal(ids,r['ids']);a=float(r['a']);b=float(r['b']);t,y=down(c,l,d,ids,r['q'],v);assert np.array_equal(y,r['o']),(v,l,c,'bits differ')
   ref[c]+=k*np.array([a,b]);cand[c]+=k*np.array([a,t]);print(f'L{l} x{k} c{c} gu={a:.3f} down={b:.3f}->{t:.3f} bits equal',file=sys.stderr,flush=True)
 baseline=max(ref.sum(1));actual=max(cand.sum(1));print('reference',ref.tolist(),'candidate',cand.tolist(),'saved',baseline-actual,file=sys.stderr)
 measured=np.zeros(3)
 for line in open('../../draft2/work/cards/trace8.log'):
  if line.startswith('MRI layer=') and 'part=expert_' in line:
   m=dict(p.split('=',1) for p in line.split()[1:]);measured[int(m['card'])]+=float(m['us'])-1.5*int(m['launches'])
 err=abs(baseline/max(measured)-1);print('trace8 less stamps',measured,'error',err,file=sys.stderr);assert err<=.05
 return actual
if __name__=='__main__':print(f'{score(sys.argv[1]):.3f}')
