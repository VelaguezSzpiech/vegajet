import json,pathlib,subprocess
slug='iq-prefill-q5x4';p=pathlib.Path('../src/proofs')/slug;p.mkdir(exist_ok=True)
def write(file,d): (p/file).write_text(json.dumps(d,indent=2)+'\n')
ref='Any changed partial, KV or logit, slower whole tile or less than 384 us/input on matched attention tiles'
write('p.json',dict(id=slug,before=dict(layer_overhead_us=549.2),after=dict(layer_overhead_us=537.2),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='PROOF.md, UPDATE 28d and 28f')),refuted_if=ref))
args=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
subprocess.run([str(pathlib.Path('../../gate/math_engine/iron-rule').absolute()),*args],cwd=p,check=True)
inputs=[('rank zero QB+OA+OB us',103,'MEASURED','UPDATE 28d'),('weight blocks/rank zero',172032,'DERIVED','PROOF.md'),('attention us',5846.4,'MEASURED','main/work/t43/pre2000.log'),('overhead us',549.2,'MEASURED','UPDATE 28f')]
write('proof.json',dict(claim='New four-token Q5_K projection for full prefill attention tiles, per input',baseline_us=27463.77399588272,forecast_us=26983.77399588272,inputs=[dict(name=a,value=b,label=c,source=d) for a,b,c,d in inputs],iron_rule=[args],refuted_if=ref))
PY= 'vj_ds41_iq1m_prefill_q5x4'
c=json.load(open('../src/proofs/iq-prefill-pair/compiler.json'));c['kernel_symbol']=PY;c['code_constraints']['max_lds_bytes']=0;c['abi']['kernarg_bytes']=56;write('compiler.json',c)
