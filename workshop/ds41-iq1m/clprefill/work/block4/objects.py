import json,subprocess,hashlib,shutil
from pathlib import Path
D=Path('block4'); out=D/'mod'; gate=Path('../../gate/math_engine');hw=gate/'specs/hw/3x_mi50_gfx906.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for src in Path('pre10/mod').glob('*.hsaco'):
 if src.stem=='vj_kfd_base' or src.stem in {f'vj_ds41_tile_gu_q1_0_k{k}' for k in (8,16)}:shutil.copyfile(src,out/src.name)
with (out/'SHA256SUMS').open('w') as f:
 for p in sorted(out.glob('*.hsaco')):
  print(sha(p),p.stat().st_size,p.name,file=f)
  if p.stem=='vj_kfd_base':continue
  k=int(p.stem.split('_k')[-1]);grid=64*768*(4 if 'split4' in p.stem else 1)
  plan=dict(verdict='PROVED',kernel_symbol=p.stem,block_size=256,grid=grid,dispatches=1,hw_sha256=sha(hw),hsaco_sha256=sha(p),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=json.load(open('../src/proofs/iq-tile-block4-q1/p.json'))),code_constraints=dict(max_vgpr=64,max_sgpr=102,max_spills=0,max_text_bytes=24575,max_flat_load=0,max_s_bfe_i64=0,min_waves_per_simd=4))
  prop=D/(p.stem+'.json');prop.write_text(json.dumps(plan))
  r=subprocess.run(['python3',gate/'tools/iron_rule_compiler_gate.py','--hw',hw,'--hsaco',p,'--proposal',prop,'--actual-block','256','--actual-grid',str(grid),'--actual-dispatches','1'],capture_output=True,text=True)
  (D/(p.stem+'.receipt')).write_text(r.stdout);d=json.loads(r.stdout);print(p.stem,d['verdict'],d['drift_items'][:2]);assert r.returncode==0
