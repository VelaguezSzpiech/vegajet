import os,json,pathlib,subprocess
p=pathlib.Path('../src/proofs/attn-index');p.mkdir(exist_ok=True)
ref='L20 1M score fails to save 120 us or whole distributed index slower, or any changed score bit, mask or pick'
prop=dict(id='attn-index',before=dict(layer_overhead_us=642.7+994/40),after=dict(layer_overhead_us=642.7+874/40),evidence=dict(layer_overhead_us=dict(label='DERIVED',source='UPDATE 27b plus isolated UPDATE 28a L20 score; PROOF.md')),refuted_if=ref)
(p/'p.json').write_text(json.dumps(prop,indent=2)+'\n')
cmd=['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']
r=json.loads(subprocess.check_output([os.path.abspath('../../gate/math_engine/iron-rule'),*cmd],cwd=p,text=True));print(r)
proof=dict(claim='Isolate one distributed full-length L20 score on sealed raw token, 16-head tiles plus DPP',baseline_us=r['baseline_us'],forecast_us=r['forecast_us'],inputs=[dict(name='base_us',value=642.7,label='MEASURED',source='UPDATE 27b'),dict(name='score_us',value=994,label='MEASURED',source='UPDATE 28a')],iron_rule=[cmd],refuted_if=ref)
(p/'proof.json').write_text(json.dumps(proof,indent=2)+'\n')
