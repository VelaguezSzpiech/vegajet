import sys,json; sys.path[:0]=['.','tools']
from engine import weight_sim as ws
import seal_samples, hashlib, pathlib
m=sys.argv[1]; root=pathlib.Path(sys.argv[2])
a=seal_samples.seal(root) if len(sys.argv)>3 else None
o=ws.simulate(m,root=root,anchor=a); json.dump(o,open(f'../work/sim_{m}.json','w'),indent=1)
print(o['status'],o['failed_checks']); c=o['checks']
print('codec',c['codec']['mismatches'],c['codec']['weights'],c['codec']['formats'])
for t in c['gemv']['tensors']: print(t['tensor'],'|',t['image'][:16],t['provenance'][13:],'arith %.1e l2 %.4f cos %.5f'%(t['arithmetic_worst_relative_error'],t['relative_l2_error'],t['min_cosine']),'acc',t['accumulator']['max_abs_accumulator'],t['accumulator']['max_partial_bound'],'scale',t['scales']['max_scale'],t['scales']['fp16_subnormal'],t['failed'])
u=c['union']; print(u['router_reproduces_recorded_ids'])
for k in ('one_text','independent_streams_real','independent_streams_synthetic','uniform_formula'):
    print(k,[(r['m_rows'],r['distinct_experts_per_layer'],r.get('total_bytes_per_step_per_gpu'),r.get('min_layer'),r.get('max_layer')) for r in u[k]])
print(u['synthetic_calibration'])
for r in c['formats']['candidates']: print(r['format'],r['bits_per_weight'],{k:v['total_dense_unchanged'] for k,v in r['bytes_per_step_per_gpu'].items()},[(e['tensor'][-28:],e['frame'][:5],e['sqnr_db'],round(e['relative_frobenius'],4)) for e in r['tensors']])
