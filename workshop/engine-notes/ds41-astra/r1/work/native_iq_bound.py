#!/usr/bin/env python3
"""DERIVED conditional streaming ceiling, not a simulator or card result.

Replace only IQ-format codebooks with direct 2-bit magnitude/trit fields.
Keep sign codes and scales compact. Q1_0 is already direct and unchanged.
Assume all affected weight bytes stream at 842 GB/s with FREE arithmetic,
FREE launches and FREE conversion. No residency penalty is charged.
"""
import collections, contextlib, csv, io, json, pathlib, statistics, sys
P = pathlib.Path('/srv/dev/projects/ds41-iq1m')
E = {int(r['layer']): r for r in csv.DictReader(open(P/'mri/mri_experts.csv'))}
# Old/new bytes per 256 weights. IQ2 signs retain 7 bits per octet.
S = {'Q1_0': (36,36), 'IQ1_S': (50,50), 'IQ1_M': (56,56), 'IQ2_XS': (74,74), 'IQ2_XXS': (66,66)}
out = {'label':'DERIVED conditional HBM-streaming upper ceiling',
       'bandwidth_GBs':842, 'block_bytes':S,
       'limits':'Not a universal impossibility proof. Assumes streamed weights, unchanged Q1_0 and queue dependencies. Replay error 0.02 to 0.4 ms; compare within-replay differences.'}
for context in (1200,1047920):
    sys.argv=['dag',str(P/f'clctx/work/traces/comb2.p{context}.tsv'),'1','1']
    ns={'__name__':'offline_replay'}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile((P/'clattn/work/dagbase.py').read_text(),'dagbase.py','exec'),ns)
    values=collections.defaultdict(list)
    for sample in ns['res']:
        N,dep,pure,role,Q,T,first,tail,by=ns['build'](sample)
        replay=lambda p:ns['span'](N,dep,p,Q,first,lambda q,i:True)[0]+tail
        new=dict(pure); count=collections.Counter(); bycard=collections.Counter()
        for k in N:
            if k.part!='routed':continue
            op='gate_up' if k.n.startswith('gu_') else 'down' if k.n.startswith('down_') else None
            if not op:continue
            r=E[k.layer]; fmt=r[op+'_format']
            if fmt not in S or fmt=='Q1_0':continue
            oldb,newb=S[fmt]
            # Dimensions: six experts/card, 768 intermediate and 5120 hidden.
            nblock=6*768*5120//256*(2 if op=='gate_up' else 1)
            floor=nblock*newb/842000.+1.6
            new[k]=min(pure[k],floor)
            count[k.r]+=1;bycard[k.r]+=pure[k]-new[k]
        assert all(count[r]==52 for r in (0,1,2)),count
        values['trace_us'].append(T);values['baseline_replay_us'].append(replay(pure))
        values['direct_code_ceiling_us'].append(replay(pure)-replay(new))
        for r,v in bycard.items():values[f'local_saving_card{r}_us'].append(v)
    out[str(context)]={k:round(statistics.mean(v),3) for k,v in values.items()}
    out[str(context)]['samples']=len(ns['res'])
print(json.dumps(out,indent=2))
