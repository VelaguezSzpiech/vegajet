from pathlib import Path as P
import json,subprocess,hashlib
r=P('../../gate/math_engine');h=r/'specs/hw/3x_mi50_gfx906.json';q=P('../src/proofs/dense-m1-mixpair/p.json');model='ds41_iq1m_tp3'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
receipt=json.loads(subprocess.check_output([r/'iron-rule','ram-prove','--model',model,'--proposal',q]))
for mod,items in {'dense_row1':[('dense_q5k_gu_row1_f32',120,320,64),('dense_q8_0_row1_f32',120,320,56)],'state':[('state_mix_m1',60,256,184)],'mixpair':[('mixpair_gu',180,320,248),('mixpair_qa',180,320,240)]}.items():
 f=P('pair/mod')/f'vj_ds41_iq1m_{mod}.hsaco'
 assert [l.split() for l in (f.parent/'SHA256SUMS').read_text().splitlines() if l.split()[-1]==f.name]==[[sha(f),str(f.stat().st_size),f.name]]
 for sym,grid,block,size in items:
  p=dict(verdict=receipt['verdict'],kernel_symbol=f'vj_ds41_iq1m_{sym}',grid=grid,dispatches=1,block_size=block,max_vgpr=64,kernarg_bytes=size,hw_sha256=sha(h),hsaco_sha256=sha(f),ram_proposal=dict(model=model,proposal=json.loads(q.read_text())))
  out=P(f'pair/{f.parent.name}-{sym}-{block}.json');out.write_text(json.dumps(p))
  v=subprocess.run(['python3',r/'tools/iron_rule_compiler_gate.py','--hw',h,'--proposal',out,'--hsaco',f,'--actual-block',str(block),'--actual-grid',str(grid),'--actual-dispatches','1'],capture_output=True,text=True)
  report=json.loads(v.stdout);out.with_suffix('.report.json').write_text(v.stdout)
  if v.returncode:raise RuntimeError(report['drift_items'])
  a=report['actual'];print(f.parent.name,sym,block,report['verdict'],a['vgpr_count'],a['waves_per_cu'],a['text_bytes'])
