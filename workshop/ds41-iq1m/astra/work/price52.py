import json,pathlib,subprocess
slug='iq-prefill-overlap';p=pathlib.Path('../src/proofs')/slug;p.mkdir(exist_ok=True)
def write(file,d): (p/file).write_text(json.dumps(d,indent=2)+'\n')
ref='Wrong state, premature consumption, or whole-tile saving below 480 us/input with vector post'
write('p.json',dict(id=slug,before=dict(layer_overhead_us=549.2),after=dict(layer_overhead_us=534.2),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='PROOF.md, UPDATE 28f baseline')),refuted_if=ref))
args=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
subprocess.run([str(pathlib.Path('../../gate/math_engine/iron-rule').absolute()),*args],cwd=p,check=True)
inputs=[('vector post us per 80 sites',827,'MEASURED','astra/work/after48.log'),('unhidden rows of 128',24,'DERIVED','8 attention + 16 FFN, see PROOF.md'),('attention us',5846.4,'MEASURED','main/work/t43/pre2000.log'),('ffn us',6016.5,'MEASURED','main/work/t43/pre2000.log'),('overhead us',549.2,'MEASURED','UPDATE 28f')]
write('proof.json',dict(claim='Hide host vector residuals of completed prefill rows under the next attention or FFN stripe, per full-tile input',baseline_us=27463.77399588272,forecast_us=26863.77399588272,inputs=[dict(name=a,value=b,label=c,source=d) for a,b,c,d in inputs],iron_rule=[args],refuted_if=ref))
