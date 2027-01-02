import hashlib, json, pathlib, subprocess, sys
P=pathlib.Path
root=P('../../gate/math_engine')
hashfile=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
f=P(sys.argv[1]); hw='3x_mi50_gfx906'
manifest=(f.parent/'SHA256SUMS').read_text().splitlines()
assert [l.split() for l in manifest if l.split()[-1]==f.name]==[[hashfile(f),str(f.stat().st_size),f.name]]
receipt=json.loads(subprocess.check_output([root/'iron-rule','ram-prove','--model','ds41_iq1m_tp3','--proposal','../src/proofs/attn-dense-row1-v2/p.json']))
for extra in [0,14336,24576,36864]:
 p=dict(verdict=receipt['verdict'],kernel_symbol='vj_ds41_iq1m_dense_q5k_row1_f32',grid=240,dispatches=1,block_size=256,max_vgpr=64,dynamic_lds_bytes=extra,hw_sha256=hashfile(root/'specs/hw'/f'{hw}.json'),hsaco_sha256=hashfile(f),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=json.loads(P('../src/proofs/attn-dense-row1-v2/p.json').read_text())))
 out=P(f'm1/contract-{extra}.json');out.write_text(json.dumps(p))
 r=subprocess.run(['python3',root/'tools/iron_rule_compiler_gate.py','--hw',root/'specs/hw'/f'{hw}.json','--proposal',out,'--hsaco',f,'--actual-block','256','--actual-grid','240','--actual-dispatches','1'],capture_output=True,text=True)
 P(f'm1/report-{extra}.json').write_text(r.stdout)
 if r.returncode: print(r.stderr[:400],r.stdout[:800]);sys.exit(r.returncode)
 print(extra,json.loads(r.stdout)['verdict'])
