import json,subprocess,hashlib,sys
from pathlib import Path
D=Path(sys.argv[1]);out=D/'mod'; gate=Path('../../gate/math_engine');hw=gate/'specs/hw/3x_mi50_gfx906.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
# One representative dispatch per entry, 1024 prompt positions rank 0,
# except 2048 input (rank 1) and the head (one row padded to 16).
shapes={'dn_q5k_k16':(20,64,1),'gu_q5k_k16':(3,64,1),'q8_5120':(7,24,1),'q5k_1280':(48,64,1),'q5k_3072':(20,64,1),'q5k_2048':(20,64,1),'q5k_4096':(4,64,3),'q5k_5120':(169,1,1)}
for name,(x,y,z) in shapes.items():
 p=out/('vj_ds41_tile_'+name+'.hsaco'); grid=x*y*z*256
 r=subprocess.run(['python3','../src/tools/vj_strict_gate.py','--max-vgpr','64','--src','../src/ops/kernels/vj_ds41_iq1m_tile_gemm.hip',p],capture_output=True,text=True); print(r.stdout.splitlines()[-1]);assert r.returncode==0
 plan=dict(verdict='PROVED',kernel_symbol=p.stem,block_size=256,grid=grid,dispatches=1,hw_sha256=sha(hw),hsaco_sha256=sha(p),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=json.load(open('../src/proofs/iq-tile-width/p.json'))),code_constraints=dict(max_vgpr=64,max_sgpr=102,max_spills=0,max_text_bytes=24575,max_flat_load=0,max_s_bfe_i64=0,min_waves_per_simd=4))
 prop=D/(p.stem+'.json');prop.write_text(json.dumps(plan))
 r=subprocess.run(['python3',gate/'tools/iron_rule_compiler_gate.py','--hw',hw,'--hsaco',p,'--proposal',prop,'--actual-block','256','--actual-grid',str(grid),'--actual-dispatches','1'],capture_output=True,text=True)
 (D/(p.stem+'.receipt')).write_text(r.stdout);d=json.loads(r.stdout);print(p.stem,d['verdict'],d['drift_items'][:2]);assert r.returncode==0
