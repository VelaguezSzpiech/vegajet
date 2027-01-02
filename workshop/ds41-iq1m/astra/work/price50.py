import json,pathlib,subprocess
root=pathlib.Path('../src/proofs')
for slug,claim,delta,inputs,ref in [
 ('iq-prefill-lean','Full 64-row prefill grouped sites: scratch reuse and omit unused normalized rows, per input',3.0,[('H2D GB/s',14.06,'MEASURED','COMMON budget'),('scratch bytes',24576,'DERIVED','HcCarry::scratch'),('unused sites',32,'DERIVED','40 minus 8 index consumers')],'Changed output, stale workspace, or combined prepare+router saving below 96 us/input'),
 ('iq-prefill-wide','Full 64-row prefill paired FFN: 16 rows per three-rank submission and contiguous copies, per input',1.18,[('launch us',1.27,'MEASURED','qwen4-race UPDATE 32'),('extra paired fraction',0.0511,'DERIVED','t26/split26 test-prose see PROOF.md'),('hot GU us',63,'MEASURED','UPDATE 28d')],'Mismatch, lease error, or FFN improvement below 37.76 us/input on matched full tiles')]:
 p=root/slug;p.mkdir(exist_ok=True)
 def write(file,d): (p/file).write_text(json.dumps(d,indent=2)+'\n')
 write('p.json',dict(id=slug,before=dict(layer_overhead_us=549.2),after=dict(layer_overhead_us=round(549.2-delta,3)),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='PROOF.md, UPDATE 28f baseline')),refuted_if=ref))
 args=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
 subprocess.run([str(pathlib.Path('../../gate/math_engine/iron-rule').absolute()),*args],cwd=p,check=True)
 inputs.append(('overhead us',549.2,'MEASURED','UPDATE 28f'))
 write('proof.json',dict(claim=claim,baseline_us=27463.77399588272,forecast_us=27463.77399588272-40*delta,inputs=[dict(name=a,value=b,label=c,source=d) for a,b,c,d in inputs],iron_rule=[args],refuted_if=ref))
