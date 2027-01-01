import json,sys,pathlib,subprocess
slug,delta,claim,source,md=sys.argv[1:];delta=float(delta)
d=pathlib.Path('../src/proofs')/slug; d.mkdir(exist_ok=True)
r=f'less than {round(delta*40,1)} us saved per matched raw step, any equal-input failure, spill or occupancy below 6 waves per SIMD'
p=dict(id=slug,before={'layer_overhead_us':626.1},after={'layer_overhead_us':round(626.1-delta,2)},evidence={'layer_overhead_us':dict(label='DERIVED',source=source)},refuted_if=r)
(d/'p.json').write_text(json.dumps(p,indent=2)+'\n')
a=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']; g=pathlib.Path('../../gate/math_engine/iron-rule').resolve()
out=subprocess.check_output([g,*a],cwd=d); pathlib.Path(slug+'.log').write_bytes(out); v=json.loads(out); assert v['ok']
b,f=round(v['baseline_us'],2),round(v['forecast_us'],2)
j=dict(claim=claim+'; conditional raw step bound',baseline_us=b,forecast_us=f,inputs=[dict(name='layer_overhead_us',value=626.1,label='MEASURED',source='UPDATE 24'),dict(name='exposed_us_per_layer',value=delta,label='DERIVED',source=source)],iron_rule=[a],refuted_if=r)
(d/'proof.json').write_text(json.dumps(j,indent=2)+'\n')
(d/'PROOF.md').write_text(f'# {claim}\n\n'+md+f'\n\nDERIVED scenario, not latency simulation: {source}. Unchanged distinct HBM bytes and misses, exchanges and dispatch count. UPDATE 24 reads + RAM wait 7628.38 us plus 40 layers at 626.1 -> {626.1-delta:.2f} us overhead: {b} -> {f} us. Reject if {r}. Standalone against hs25, never add these opportunities. No measured_v1 for this symbol on this model; ram-prove per UPDATE 24.\n')
print(slug,b,f)
