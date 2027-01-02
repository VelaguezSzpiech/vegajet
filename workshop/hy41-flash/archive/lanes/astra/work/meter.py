"""Expert scorer. Measured clock normalization uses only power samples, not MRI durations.
Seven GU pairs, three separate down codecs; FULL=1 checks every pair on each rank.
"""
from score import *
from pathlib import Path
import statistics
log=lambda *x:print(*x,file=sys.stderr,flush=True)
root=Path('../../draft2/work/cards');prefix=key()
samples=[list(map(float,row.split())) for row in open(root/'trace8-power.txt')]
clock=[statistics.median(r[2*c+2] for r in samples if min(r[1::2])>130) for c in range(3)]
measured=np.zeros(3)
for line in open(root/'trace8.log'):
 if line.startswith('MRI layer=') and 'part=expert_' in line:
  m=dict(x.split('=',1) for x in line.split()[1:]);measured[int(m['card'])]+=float(m['us'])-1.5*int(m['launches'])
assert card.DEFAULT['clock']==1725. and card.DEFAULT['launch']==1.27
# Convert the default model's post-launch cycles at the observed rank clock.
# Retain its dispatch cycles, not a resimulation of the group issue interval.
def normalize(t,c):return 1.27+(t-1.27)*1725./clock[c]
def candidate(v,l,d,c,r):
 f=D/f'dp{v}_{d}.hsaco';n=int(v.split('_')[0]);args=ka[c,l];w,i,_,qa,part,sync,out,stride,abi=struct.unpack('<7Q2I',args)
 assert abi==0x534c3634 and stride==48*64*BB[d]
 ids=ids_for(l);assert np.array_equal(ids,r['ids'])
 data=np.load(cache/f'{prefix}.{l}.{c}.down.npy',mmap_mode='r');assert data.shape==(16,stride)
 digest=hashlib.sha256(f.read_bytes()+args+data.tobytes()+ids.tobytes()+r['q'].tobytes()+r['o'].tobytes()).hexdigest()
 result=cache/f'{prefix}.{digest}.equal'
 if result.exists():return float(result.read_text())
 if os.getenv('CACHE_ONLY'):raise RuntimeError('uncached candidate')
 s=zero(1536);o=np.full(6144,255,'u1')
 mem=[(i,ids.view('u1')),(qa,r['q'].copy()),(part,zero(196608)),(sync,s),(out,o)]+[(w+int(e)*stride,data[j]) for j,e in enumerate(ids)]
 t=call(f,args,n,mem,c)
 if s.any() or not np.array_equal(o,r['o']):raise ValueError((l,c,v,'bits differ'))
 tmp=result.with_suffix('.tmp');tmp.write_text(str(t));tmp.replace(result);return t

def gu_candidate(v,l,c,r):
 name,args=guargs[c,l];w,i,u,p,_,s,stride,clamp,_,_,_,_,wt,qa=struct.unpack('<6QIf4I2Q',args)
 ids=ids_for(l);j=int(v[1:].split('_')[0]);f=D/v/(name+'.hsaco');assert j in (1,2,3,6)
 data=np.load(cache/f'{prefix}.{l}.{c}.gu.npy',mmap_mode='r');assert data.shape==(16,stride)
 rng=np.random.default_rng(l+174);x=rng.standard_normal(1536).astype('f4')*.25;route=rng.uniform(.05,.4,16).astype('f4');z=zero(36864);sync=zero(1024)
 digest=hashlib.sha256(f.read_bytes()+args+data.tobytes()+ids.tobytes()+x.tobytes()+route.tobytes()+r['q'].tobytes()).hexdigest()
 result=cache/f'{prefix}.{digest}.equal'
 if result.exists():return float(result.read_text())
 if os.getenv('CACHE_ONLY'):raise RuntimeError('uncached GU candidate')
 mem=[(i,ids.view('u1')),(u,x.view('u1')),(wt,route.view('u1')),(p,zero(393216)),(s,sync),(qa,z)]+[(w+int(e)*stride,data[h]) for h,e in enumerate(ids)]
 t=call(f,args,768//j,mem,c)
 if sync.any() or not np.array_equal(z,r['q']):raise ValueError((l,c,v,'bits differ'))
 tmp=result.with_suffix('.tmp');tmp.write_text(str(t));tmp.replace(result);return t

def meter(v,full=False):
 log('SIMULATED',card.VERSION,'dram=520',clock,v,'full',full)
 ref=np.zeros(3);cand=np.zeros(3);rawref=np.zeros(3);items=[]
 combo=v.startswith('combo:')
 if combo:
  gs=v.split(':')[1].split(',')
  if len(gs)==1:gs=gs*6
  gpick=dict(zip(('16','22','22_18','18','21','23'),gs,strict=True))
  assert all(q=='base' or q.startswith('g1_') for q in gs)
  ds=v.split(':')[2:] or ['768_la','768_l','768_s']
  dpick=dict(zip((18,21,23),ds,strict=True));assert all(q=='base' or q.startswith('768') for q in ds)
 for l,g,u,d,k in pairs:
  n=k if full else {3:7,10:11,36:23}.get(l,0)
  for c in range(3):
   path=cache/f'{prefix}.{l}.{c}.npz'
   with np.load(path) as r:
    assert np.array_equal(r['ids'],ids_for(l));a=float(r['a']);b=float(r['b'])
    ref[c]+=k*normalize(a,c)+n*normalize(b,c);rawref[c]+=k*a+n*b
    if combo:
     q=gpick[str(g) if g==u else f'{g}_{u}']
     if q=='base':cand[c]+=k*normalize(a,c)
     else:items.append((path,l,d,c,k,q))
     if dpick[d]=='base':cand[c]+=n*normalize(b,c)
     elif n:items.append((path,l,d,c,n,dpick[d]))
    elif v.startswith('g'):
     cand[c]+=n*normalize(b,c);items.append((path,l,d,c,k,v))
    else:
     cand[c]+=k*normalize(a,c)
     if n:items.append((path,l,d,c,n,v))
 err=abs(max(ref)/max(measured)-1);log('raw',rawref,'clock-normalized',ref,'measured',measured,'error',err)
 if err>.05:raise ValueError('calibration failed')
 for path,l,d,c,n,component in items:
  with np.load(path) as r:
   if v.startswith('mix:'):
    choice=dict(zip((18,21,23),v.split(':')[1:],strict=True))[d]
    assert choice.startswith('768')
    t=candidate(choice,l,d,c,r)
   else:t=gu_candidate(component,l,c,r) if component.startswith('g') else candidate(component,l,d,c,r)
   cand[c]+=n*normalize(t,c);log(l,c,d,n,float(r['a' if component.startswith('g') else 'b']),t,'equal')
 log('candidate',cand,'saved',max(ref)-max(cand));return max(cand)
if __name__=='__main__':print('%.3f'%meter(sys.argv[1],bool(int(os.getenv('FULL','0')))))
