#!/usr/bin/env python3
"""Conditional expert ceilings; same-replay differences, not GPU speedups."""
import collections,contextlib,csv,io,json,pathlib,statistics,sys
P=pathlib.Path('/srv/dev/projects/ds41-iq1m')
E={int(r['layer']):r for r in csv.DictReader(open(P/'mri/mri_experts.csv'))}
B={'Q1_0':36,'IQ1_S':50,'IQ1_M':56,'IQ2_XS':74,'IQ2_XXS':66}
out={'label':'DERIVED conditional expert bounds','bandwidth_GBs':842,'launch_us':1.6,
'assumptions':['Each affected packed weight streams once; arithmetic and all other work free.',
'Unchanged dependencies, routes, number of launches. min(old,floor) retains faster old nodes.',
'All-format ceiling is a sensitivity screen, not an implemented design.',
'Radix81 optimistic extension covers IQ1_S gate/up AND down, although only gate/up was built.',
'No conversion or lost-residency cost charged. Replay discrepancy envelope 20-400 us.']}
for ctx in (1200,1047920):
 sys.argv=['dag',str(P/f'clctx/work/traces/comb2.p{ctx}.tsv'),'1','1'];ns={'__name__':'replay'}
 with contextlib.redirect_stdout(io.StringIO()):exec(compile((P/'clattn/work/dagbase.py').read_text(),'dagbase.py','exec'),ns)
 vals=collections.defaultdict(list)
 for sample in ns['res']:
  N,dep,pure,role,Q,T,first,tail,by=ns['build'](sample)
  def replay(p):return ns['span'](N,dep,p,Q,first,lambda q,i:True)[0]+tail
  base=replay(pure);vals['trace_us'].append(T);vals['replay_us'].append(base)
  for case in ('all_native','iq1s_radix81_both','iq1s_radix81_gu'):
   p=dict(pure);counts=collections.Counter()
   for k in N:
    if k.part!='routed':continue
    op='gate_up' if k.n.startswith('gu_') else 'down' if k.n.startswith('down_') else None
    if not op:continue
    fmt=E[k.layer][op+'_format']
    if case!='all_native' and (fmt!='IQ1_S' or (case.endswith('_gu') and op!='gate_up')):continue
    byte_count=B[fmt] if case=='all_native' else 64
    nblocks=6*768*5120//256*(2 if op=='gate_up' else 1)
    p[k]=min(p[k],nblocks*byte_count/842000+1.6);counts[k.r]+=1
   expected={'all_native':80,'iq1s_radix81_both':40,'iq1s_radix81_gu':14}[case]
   assert all(counts[r]==expected for r in range(3)),counts
   vals[case+'_ceiling_us'].append(base-replay(p))
 out[str(ctx)]={k:{'mean':round(statistics.mean(v),3),'min':round(min(v),3),'max':round(max(v),3)} for k,v in vals.items()}
print(json.dumps(out,indent=2))
