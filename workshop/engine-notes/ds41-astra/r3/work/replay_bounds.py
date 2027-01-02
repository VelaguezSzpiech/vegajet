"""CPU-only, same-replay counterfactual deltas. No feasible optimization claim."""
import collections,contextlib,io,json,runpy,statistics as st,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
output={}
for pos,m in [(1200,1),(1047920,1),(1200,6),(1047920,6)]:
    sys.argv=['dag',f'/srv/dev/projects/ds41-iq1m/clctx/work/traces/comb2.p{pos}.tsv',str(m),'1']
    with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path(str(root/'tmp/dagbase.py'))
    result=collections.defaultdict(list)
    for x in g['res']:
        N,dep,pure,role,Q,T,first,ht,by=g['build'](x)
        def span(p=pure,d=dep): return g['span'](N,d,p,Q,first,lambda q,i:True)[0]+ht
        base=span();result['baseline_replay_us'].append(base);result['measured_trace_us'].append(T)
        for cap in [0,2,5]:
            d={k:[(p,min(v,cap)) for p,v in edges] for k,edges in dep.items()}
            result[f'host_enqueue_lag_cap_{cap}_saved_us'].append(base-span(d=d))
        if m==1 and pos==1047920:
            for ls,name in [({2,8,14},'early'),({20},'layer20'),({24,28,32,36},'late')]:
                for names,part in [(('wave_score',),'score'),(('idx_select','radix_','cut_','long_sel'),'selection'),(('wave_score','idx_select','radix_','cut_','long_sel'),'pipeline')]:
                    p={k:0 if k.layer in ls and k.n.startswith(names) else v for k,v in pure.items()}
                    result[name+'_'+part+'_zero_saved_us'].append(base-span(p=p))
    output[f'p{pos}_m{m}']={k:round(st.mean(v),3) for k,v in result.items()}
print(json.dumps({'classification':'DERIVED counterfactual bounds, not forecasts; use same-replay deltas','cases':output},indent=2))
