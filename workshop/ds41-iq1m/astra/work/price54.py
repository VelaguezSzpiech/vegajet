import json,pathlib,subprocess
slug='iq-prefill-hc8';p=pathlib.Path('../src/proofs')/slug;p.mkdir(exist_ok=True)
def write(file,d): (p/file).write_text(json.dumps(d,indent=2)+'\n')
ref='Any wrong coefficient, status, output or stale row, slower tile or less than 512 us/input combined prepare and router gain'
write('p.json',dict(id=slug,before=dict(layer_overhead_us=549.2),after=dict(layer_overhead_us=533.2),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='PROOF.md, UPDATE 28f and 28h')),refuted_if=ref))
args=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
subprocess.run([str(pathlib.Path('../../gate/math_engine/iron-rule').absolute()),*args],cwd=p,check=True)
inputs=[('rank zero HC site us',21,'MEASURED','UPDATE 28h'),('read GB/s',787,'MEASURED','UPDATE 10'),('groups per site',49,'DERIVED','48 half dots and one collapse'),('overhead us',549.2,'MEASURED','UPDATE 28f')]
write('proof.json',dict(claim='Tile eight FP32 hyperconnection rows in one prefill grid at each of two sites, per input',baseline_us=27463.77399588272,forecast_us=26823.77399588272,inputs=[dict(name=a,value=b,label=c,source=d) for a,b,c,d in inputs],iron_rule=[args],refuted_if=ref))
c=json.load(open('../src/proofs/iq-prefill-pair/compiler.json'));c['kernel_symbol']='vj_ds41_iq1m_prefill_hc8';c['abi']['kernarg_bytes']=152;write('compiler.json',c)
