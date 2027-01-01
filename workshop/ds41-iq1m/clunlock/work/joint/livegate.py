from pathlib import Path
import hashlib,json,subprocess,sys,re
r=Path(__file__).resolve().parents[1]
src=r.parent/'src'
g=r.parent.parent/'gate/math_engine'
hw=g/'specs/hw/3x_mi50_gfx906.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
proof=json.loads((src/'proofs/iq1-live-grid/p.json').read_text())
manifest=(src/'cmake/hsaco_manifest.cmake').read_text()
gates=(src/'ops/kernels/hsaco_gates.txt').read_text()
mod=r.parent.parent/'clmega/work/mod/m6'
for tail,grids in [('down_m6_f32_'+t,(320,640)) for t in ['iq1s','iq1m','iq2xs']]+[('down_m1_f32_q1_0',(80,640)),('down_m1_f32_iq2xxs',(320,640)),('gu_m6_f32_q1_0',(24*36,)),('gu_m6z_f32_q1_0',(24*6*22,))]:
 sym='vj_ds41_iq1m_'+tail;w=256
 obj=mod/f'{sym}.hsaco'
 source=src/re.search(r'NAME '+sym+r' SRC (\S+)',manifest)[1]
 cap=64 if re.search('^'+sym+' tiled$',gates,re.M) else 48
 subprocess.run([sys.executable,src/'tools/vj_strict_gate.py','--max-vgpr',str(cap),'--src',source,obj],check=True)
 for grid in grids:
  p=dict(verdict='PROVED',kernel_symbol=sym,block_size=w,grid=grid*w,dispatches=1,hw_sha256=sha(hw),hsaco_sha256=sha(obj),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=proof))
  path=r/f'joint/{sym}-{grid}.json';path.write_text(json.dumps(p))
  out=subprocess.run([sys.executable,g/'tools/iron_rule_compiler_gate.py','--proposal',path,'--hw',hw,'--hsaco',obj,'--actual-block',str(w),'--actual-grid',str(w*grid),'--actual-dispatches','1'],capture_output=True,text=True)
  res=json.loads(out.stdout); print(sym,w,grid,res['verdict'],res.get('drift_items'),flush=True)
  if out.returncode or res['verdict']!='VERIFIED_1TO1':sys.exit(1)
