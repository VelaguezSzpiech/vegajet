import collections,contextlib,io,json,runpy,statistics as st,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];out={}
for p in [1200,1047856]:
 for m in [2,3,4,5]:
  sys.argv=['dag',str(root.parent/'r2/work/traces'/f'targetrows2.p{p}.tsv'),str(m),'0']
  with contextlib.redirect_stdout(io.StringIO()):g=runpy.run_path(str(root/'tmp/dagbase-rows.py'))
  v=collections.defaultdict(list)
  for x in g['res']:
   N,dep,pure,role,Q,T,first,ht,by=g['build'](x)
   def span(p=pure,keep=lambda q,i:True):return g['span'](N,dep,p,Q,first,keep)[0]+ht
   base=span();v['trace_us'].append(T);v['replay_us'].append(base);v['free_queue_saved_us'].append(base-span(keep=lambda q,i:False))
   for name,f in [('index',lambda k:k.n.startswith(('idx_select','radix_','cut_','long_sel','wave_score'))),('selector',lambda k:k.n.startswith('idx_select')),('copies',lambda k:k.n=='kfd_memcpy_u32')]:
    pp={k:0 if f(k) else t for k,t in pure.items()};v[name+'_zero_saved_us'].append(base-span(pp))
  out[f'p{p}_m{m}']={k:round(st.mean(a),3) for k,a in v.items()}
print(json.dumps({'classification':'DERIVED unattainable free-work counterfactuals, same replay deltas, targetrows2 r3 baseline; not speed forecasts','cases':out},indent=2))
