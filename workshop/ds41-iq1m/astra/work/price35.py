import json,sys,pathlib,subprocess,os
slug,source,ref=sys.argv[1:4]; gain=float(sys.argv[4]); name=sys.argv[5];value=float(sys.argv[6]); before=float(sys.argv[7]) if len(sys.argv)>7 else 642.7
p=pathlib.Path('../src/proofs')/slug;p.mkdir(exist_ok=True)
def write(n,v): (p/n).write_text(json.dumps(v,indent=2)+'\n')
write('p.json',dict(id=slug,before=dict(layer_overhead_us=before),after=dict(layer_overhead_us=before-gain/40),evidence=dict(layer_overhead_us=dict(label='DERIVED',source=source+'; see PROOF.md')),refuted_if=ref))
a=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
r=subprocess.check_output([os.path.abspath('../../gate/math_engine/iron-rule')]+a,cwd=p);print(r.decode()[:500]);v=json.loads(r)
write('proof.json',dict(claim=slug+' standalone raw M1 step sensitivity (sealed UPDATE 27b common overhead)',baseline_us=v['baseline_us'],forecast_us=v['forecast_us'],inputs=[dict(name=name,value=value,label='MEASURED',source=source),dict(name='sealed overhead',value=642.7,label='MEASURED',source='UPDATE 27b')],iron_rule=[a],refuted_if=ref))
