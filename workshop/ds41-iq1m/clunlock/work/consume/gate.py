from pathlib import Path
import hashlib,json,subprocess,sys
r=Path(__file__).resolve().parents[1]
g=r.parent.parent/'gate/math_engine'
hw=g/'specs/hw/3x_mi50_gfx906.json'
src=r.parent/'src'
mod=r/'step/pl2/mod'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
base='vj_ds41_iq1m_lut_'
for obj,entries in [(mod/(base+'iq1s.hsaco'),[('gu_iq1s',1024,[120]),('down_iq1s',1024,[108,48]),('gu_sum',256,[108,48]),('down_sum',256,[120])]),(r/'consume/q1.hsaco',[('gu_sum_q1',64,[432,192])]),(r/'consume/down.hsaco',[('down_iq1s',1024,[108,48])])]:
 candidate=obj.name=='down.hsaco'
 hip=r/'consume/down.hip' if candidate else src/('ops/kernels/vj_ds41_iq1m_lut_q1_0.hip' if obj.name=='q1.hsaco' else 'ops/kernels/vj_ds41_iq1m_lut_iq1s.hip')
 subprocess.run([sys.executable,src/'tools/vj_strict_gate.py','--max-vgpr','32','--src',hip,obj],check=True)
 for sym,w,grids in entries:
  for grid in grids:
   proof=src/'proofs'/('iq1-down-consume' if candidate else ('q1-gu-lut' if obj.name=='q1.hsaco' else 'iq1-sum-tables'))/'p.json'
   p=dict(verdict='PROVED',kernel_symbol=base+sym,block_size=w,grid=grid*w,dispatches=1,hw_sha256=sha(hw),hsaco_sha256=sha(obj),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=json.loads(proof.read_text())))
   path=r/f'consume/{obj.stem}-{sym}-{grid}.json';path.write_text(json.dumps(p))
   out=subprocess.run([sys.executable,g/'tools/iron_rule_compiler_gate.py','--proposal',path,'--hw',hw,'--hsaco',obj,'--actual-block',str(w),'--actual-grid',str(w*grid),'--actual-dispatches','1'],capture_output=True,text=True)
   res=json.loads(out.stdout);print(sym,w,grid,res['verdict'],res.get('drift_items'))
   if out.returncode or res['verdict']!='VERIFIED_1TO1':sys.exit(1)
