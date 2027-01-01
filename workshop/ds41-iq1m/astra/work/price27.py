import json,subprocess,pathlib
s='iq-csa-planes'; d=pathlib.Path('../src/proofs')/s;d.mkdir(exist_ok=True)
r='less than 2000 us saved per token at pos 1000..1999, mismatch vs scalar CPU, stale planes, or short regression > 2 percent'
p=dict(id=s,before=dict(layer_overhead_us=741.1),after=dict(layer_overhead_us=691.1),evidence={'layer_overhead_us':dict(label='DERIVED',source='UPDATE 24 626.1 + UPDATE 25 4600/40; scale growth by 24/60 CU fill, debit 38 * 20 us for plane synchronization and traffic, PROOF.md')},refuted_if=r)
(d/'p.json').write_text(json.dumps(p,indent=2)+'\n');a=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']; g=pathlib.Path('../../gate/math_engine/iron-rule').resolve()
out=subprocess.check_output([g,*a],cwd=d); pathlib.Path(s+'.log').write_bytes(out); v=json.loads(out); assert v['ok']
b,f=round(v['baseline_us'],2),round(v['forecast_us'],2)
j=dict(claim='Four workgroups per local head for long FP32 attention, raw step at saturated selection, default RAM scenario',baseline_us=b,forecast_us=f,inputs=[dict(name='short_overhead_us',value=626.1,label='MEASURED',source='UPDATE 24'),dict(name='growth_us',value=4600,label='MEASURED',source='UPDATE 25: 13.9 - 9.3 ms CSA chain'),dict(name='CU',value=60,label='DERIVED',source='sealed 3x_mi50_gfx906'),dict(name='sync_and_traffic_us',value=20,label='DERIVED',source='PROOF.md HBM, LDS and synchronization budget')],iron_rule=[a],refuted_if=r)
(d/'proof.json').write_text(json.dumps(j,indent=2)+'\n');print(b,f)
