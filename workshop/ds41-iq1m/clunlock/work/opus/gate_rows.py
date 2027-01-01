# compiler gate for the rows kernel (block 1024, 60 groups, one launch)
from pathlib import Path
import hashlib,json,subprocess,sys
r=Path(__file__).resolve().parents[1]; g=r.parent.parent/'gate/math_engine'; hw=g/'specs/hw/3x_mi50_gfx906.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
proof=json.loads((r.parent/'src/proofs/iq1-down-rows/p.json').read_text()); sym='vj_ds41_iq1m_down_rows_f32_iq1s'; obj=r/f'opus/cardmod/{sym}.hsaco'
p=dict(verdict='PROVED',kernel_symbol=sym,block_size=1024,grid=61440,dispatches=1,hw_sha256=sha(hw),hsaco_sha256=sha(obj),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=proof))
path=r/f'opus/{sym}-60.json'; path.write_text(json.dumps(p))
o=subprocess.run([sys.executable,g/'tools/iron_rule_compiler_gate.py','--proposal',path,'--hw',hw,'--hsaco',obj,'--actual-block','1024','--actual-grid','61440','--actual-dispatches','1'],capture_output=True,text=True)
print(o.stdout[:1500],o.stderr[-500:])
