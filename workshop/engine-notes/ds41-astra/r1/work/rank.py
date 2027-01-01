#!/usr/bin/env python3
"""DERIVED counterfactuals, not measured gains or kernel forecasts."""
import collections, contextlib, csv, io, json, pathlib, statistics, sys

P = pathlib.Path('/srv/dev/projects/ds41-iq1m')
experts = {int(r['layer']): r for r in csv.DictReader(open(P/'mri/mri_experts.csv'))}
out = {}
for context in (1200, 1047920):
    trace = P/f'clctx/work/traces/comb2.p{context}.tsv'
    sys.argv = ['dag', str(trace), '1', '1']
    ns = {'__name__': 'offline_replay'}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile((P/'clattn/work/dagbase.py').read_text(), 'dagbase.py', 'exec'), ns)
    rows = collections.defaultdict(list)
    violations = []
    kernels = collections.Counter()
    for sample_index, sample in enumerate(ns['res']):
        N, dep, pure, role, Q, T, first, tail, by = ns['build'](sample)
        def replay(times):
            return ns['span'](N, dep, times, Q, first, lambda q,i: True)[0] + tail
        rows['trace_us'].append(T)
        rows['original_replay_us'].append(replay(pure))
        # Preserve observed scheduling residuals as fixed per-node costs. They
        # are not credited to a kernel optimization. This is a counterfactual
        # assumption, not a measurement of dispatch cost.
        qp = {}
        for q in Q.values():
            q = [k for k in q if k.s is not None]
            for i,k in enumerate(q):
                if i:
                    j = i-1
                    qp[k] = q[j] if k.hdr >> 8 & 1 else (q[j-1] if j else None)
        residual = {}
        for k in N:
            parents = list(dep[k]) + ([(qp[k],0.)] if qp.get(k) else [])
            ready = max([first] + [p.e+g for p,g in parents])
            residual[k] = k.e - ready - pure[k]
            if residual[k] < -.02:
                violations.append(dict(sample=sample_index, card=k.r, layer=k.layer,
                    kernel=k.n, residual_us=round(residual[k],6),
                    actual_start_us=k.s, actual_end_us=k.e, own_us=pure[k],
                    parents=[dict(card=p.r,layer=p.layer,kernel=p.n,end_us=p.e,lag_us=g)
                             for p,g in parents]))
        rows['minimum_residual_us'].append(min(residual.values()))
        # Do not repair invalid edges by assigning negative execution/launch
        # time. Keep the unmodified model solely for exploratory ranking.
        baseline = replay(pure)
        predicates = {
            'gate_up': lambda k: k.part == 'routed' and k.n.startswith('gu_'),
            'down': lambda k: k.part == 'routed' and k.n.startswith('down_'),
            'experts': lambda k: k.part == 'routed' and k.n.startswith(('gu_', 'down_')),
            'IQ1_S_both': lambda k: k.part == 'routed' and ((k.n.startswith('gu_') and experts[k.layer]['gate_up_format'] == 'IQ1_S') or (k.n.startswith('down_') and experts[k.layer]['down_format'] == 'IQ1_S')),
            'dense_qb_oa_ob': lambda k: role.get(k) in ('q_b','o_a o_b post') and k.n.startswith(('dense_', 'mixpair')),
            'front_matrices': lambda k: role.get(k)=='front' and k.n.startswith(('dense_', 'mixpair')) and not (k.layer==0 and k.i < next(q.i for q in Q[k.r] if q.n=='flow_begin_m6')),
            'posts': lambda k: k.part=='chain' and k.n in ns['POST'],
            'attention': lambda k: k.n.startswith('csa_m') and 'union' not in k.n,
        }
        for name, pred in predicates.items():
            for factor in (0., .25, .5):
                times = {k: v*factor if pred(k) else v for k,v in pure.items()}
                rows[f'{name}_saving_at_{factor:g}'].append(baseline-replay(times))
        for k in N:
            if predicates['experts'](k): kernels[k.r,k.n] += 1
    out[str(context)] = {k: round(statistics.mean(v),3) for k,v in rows.items()}
    out[str(context)]['qualification'] = 'UNVALIDATED dependency model; no proof credit'
    out[str(context)]['negative_residual_count'] = len(violations)
    out[str(context)]['worst_dependency_violations'] = sorted(violations, key=lambda x:x['residual_us'])[:5]
    out[str(context)]['samples'] = len(ns['res'])
    out[str(context)]['expert_dispatches_per_sample'] = {str(k): v/len(ns['res']) for k,v in sorted(kernels.items())}
print(json.dumps(out, indent=2))
