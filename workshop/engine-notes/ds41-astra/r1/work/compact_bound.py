#!/usr/bin/env python3
"""Conditional ceilings, DERIVED from measured comb2 timelines, not a forecast."""
import collections, contextlib, io, json, pathlib, statistics, sys
P=pathlib.Path('/srv/dev/projects/ds41-iq1m')
out={'label':'DERIVED conditional dense streaming ceilings','bandwidth_GBs':842,
 'assumptions':['Every affected weight block streams once; no cache residency across steps.',
 'Arithmetic, activation reads, output writes, repacking and lost expert residency are FREE; launch cost is the stated parameter.',
 'Per-node min(old,floor) optimistically keeps any old launch already faster than the floor.',
 'Dependencies and publication edges are unchanged; differences are taken in the same replay.',
 'Coordinator replay error envelope 20 to 400 us; not a universal bound.'],
 'bytes_per_256':{'compact5':176,'direct6':208,'direct8':272}}
for ctx in (1200,1047920):
 sys.argv=['dag',str(P/f'clctx/work/traces/comb2.p{ctx}.tsv'),'1','1']; ns={'__name__':'replay'}
 with contextlib.redirect_stdout(io.StringIO()):exec(compile((P/'clattn/work/dagbase.py').read_text(),'dagbase.py','exec'),ns)
 vals=collections.defaultdict(list)
 for sample in ns['res']:
  N,dep,pure,role,Q,T,first,tail,by=ns['build'](sample)
  replay=lambda p:ns['span'](N,dep,p,Q,first,lambda q,i:True)[0]+tail
  base=replay(pure); blocks={}; pairs=collections.defaultdict(list)
  for k in N:
   heads=16 if k.r==1 else 24
   if role.get(k)=='q_b':
    assert k.n.startswith('dense_q5k'),k.n
    blocks[k]=heads*512*1280//256
   elif role.get(k)=='o_a o_b post' and k.n.startswith('dense_q5k'):
    pairs[k.r,k.layer].append(k)
  for (r,l),v in pairs.items():
   v.sort(key=lambda k:k.s);assert len(v)==2,(r,l,len(v))
   groups=2 if r==1 else 3
   blocks[v[0]]=groups*1024*4096//256
   blocks[v[1]]=5120*(groups*1024)//256
  assert len(blocks)==360,len(blocks)
  assert all(sum(v for k,v in blocks.items() if k.r==r)==40*(114688 if r==1 else 172032) for r in range(3))
  vals['trace_us'].append(T);vals['baseline_replay_us'].append(base)
  def saving(byte_count,launch=0):
   p={k:min(v,blocks[k]*byte_count/842000+launch) if k in blocks else v for k,v in pure.items()}
   return base-replay(p)
  for launch in (0.,0.8,1.3,1.6,2.,2.6,3.1):
   vals[f'compact_launch_{launch}_us'].append(saving(176,launch))
  lo,hi=0.,400.
  for _ in range(40):
   mid=(lo+hi)/2
   if saving(mid)>=1000:lo=mid
   else:hi=mid
  vals['largest_block_bytes_for_1000us'].append(lo)
  for name,pred in [('front_zero',lambda k: role.get(k)=='front' and k.n.startswith(('dense_','mixpair')) and not(k.layer==0 and k.i<next(q.i for q in Q[k.r] if q.n=='flow_begin_m6'))),('posts_zero',lambda k:k.part=='chain' and k.n in ns['POST'])]:
   p={k:0. if pred(k) else v for k,v in pure.items()};vals[name+'_ceiling_us'].append(base-replay(p))
  pred=lambda k:k.part=='chain' and k.n in ns['POST']
  p={k:min(v,1.6) if pred(k) else v for k,v in pure.items()}
  vals['posts_retaining_1p6us_launch_ceiling_us'].append(base-replay(p))
 out[str(ctx)]={k:{'mean':round(statistics.mean(v),3),'min':round(min(v),3),'max':round(max(v),3)} for k,v in vals.items()}
print(json.dumps(out,indent=2))
