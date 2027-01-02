import json,subprocess,hashlib
from pathlib import Path
D=Path('pre16');out=D/'mod'; gate=Path('../../gate/math_engine');hw=gate/'specs/hw/3x_mi50_gfx906.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for cols in (2048,3072):
 p=out/f'vj_ds41_tile_q5k_{cols}.hsaco'
 subprocess.run(['python3','../src/tools/vj_strict_gate.py','--max-vgpr','64','--src','../src/ops/kernels/vj_ds41_iq1m_tile_gemm.hip',p],check=True)
 for n in (1024,176,384,256,64,48):
  grid=5120*(n//16)
  plan=dict(verdict='PROVED',kernel_symbol=p.stem,block_size=256,grid=grid,dispatches=1,hw_sha256=sha(hw),hsaco_sha256=sha(p),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=json.load(open('../src/proofs/iq-tile-ob-owner/p.json'))),code_constraints=dict(max_vgpr=64,max_sgpr=102,max_spills=0,max_text_bytes=24575,max_flat_load=0,max_s_bfe_i64=0,min_waves_per_simd=4))
  prop=D/f'{p.stem}-{n}.json';prop.write_text(json.dumps(plan))
  r=subprocess.run(['python3',gate/'tools/iron_rule_compiler_gate.py','--hw',hw,'--hsaco',p,'--proposal',prop,'--actual-block','256','--actual-grid',str(grid),'--actual-dispatches','1'],capture_output=True,text=True)
  prop.with_suffix('.receipt').write_text(r.stdout);d=json.loads(r.stdout);print(p.stem,n,d['verdict'],d['drift_items'][:2]);assert r.returncode==0
