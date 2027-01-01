from pathlib import Path
import hashlib,json,subprocess,sys
r=Path(__file__).resolve().parents[1]
g=r.parent.parent/'gate/math_engine'
hw=g/'specs/hw/3x_mi50_gfx906.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
proof=json.loads((r.parent/'src/proofs/iq1-flat-launch/p.json').read_text())
for sym,f,w,gx,gy in (('vj_ds41_iq1m_gu_flat_f32_q1_0','vj_ds41_iq1m_gu_flat_f32_q1_0',256,24,36),('vj_ds41_iq1m_down_flat_f32_q1_0','vj_ds41_iq1m_down_flat_f32_q1_0',256,80,6),('vj_ds41_iq1m_gu_flat_f32_iq1s','vj_ds41_iq1m_gu_flat_f32_iq1s',256,96,36),('vj_ds41_iq1m_down_flat_f32_iq2xxs','vj_ds41_iq1m_down_flat_f32_iq2xxs',256,320,6)):
 grids=(gx*gy,)
 obj=r/f'opus/mod/{f}.hsaco'
 for grid in grids:
  p=dict(verdict='PROVED',kernel_symbol=sym,block_size=w,grid=grid*w,dispatches=1,hw_sha256=sha(hw),hsaco_sha256=sha(obj),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=proof))
  path=r/f'opus/{f}-{grid}.json';path.write_text(json.dumps(p))
  out=subprocess.run([sys.executable,g/'tools/iron_rule_compiler_gate.py','--proposal',path,'--hw',hw,'--hsaco',obj,'--actual-block',str(w),'--actual-grid',str(w*grid),'--actual-dispatches','1'],capture_output=True,text=True)
  res=json.loads(out.stdout); print(sym,w,grid,res['verdict'],res.get('drift_items'))
  if out.returncode or res['verdict']!='VERIFIED_1TO1':sys.exit(1)
