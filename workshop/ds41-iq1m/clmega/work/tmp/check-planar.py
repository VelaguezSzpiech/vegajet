from pathlib import Path
import subprocess as sp, json, hashlib, re
src=Path('../src'); gate=Path('../../gate/math_engine'); mod=Path('mod/m5')
hw=gate/'specs/hw/3x_mi50_gfx906.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest=(src/'cmake/hsaco_manifest.cmake').read_text()
for obj in sorted([*mod.glob('*lut_*.hsaco'),*mod.glob('*_pl.hsaco')]):
    hip=src/re.search('NAME '+obj.stem+r' SRC (\S+)',manifest)[1]
    q1='q1_0' in obj.stem
    slug='q1-gu-lut' if q1 else 'iq1-sum-tables'
    max_v=64 if 'lut_' in obj.stem or q1 else 48
    sp.run(['python3',src/'tools/vj_strict_gate.py','--gate-bin-dir','gbuild','--max-vgpr',str(max_v),'--src',hip,obj],check=True)
    symbols=set(re.findall(r'FUNC\s+GLOBAL\s+\S+\s+\d+\s+(vj_\w+)',sp.check_output(['readelf','-Ws',obj],text=True)))
    assert symbols
    for sym in sorted(symbols):
        block=64 if sym.endswith('sum_q1') else 256 if sym.endswith(('sum','_pl')) else 1024
        # Representative six-slot per token, 768-wide rank, M1 for r1/flat and M6 for grouped.
        rows=1 if sym.endswith(('_r1','_pl')) else 6
        if sym.endswith('_pl'): groups=96 if '_gu_' in sym else 640
        elif 'sum' in sym: groups=12 if q1 else 3 if '_gu_' in sym else 20
        elif q1: groups=rows*20
        else: groups=rows*(40 if rows==1 else 20) if '_gu_' in sym else rows*(36 if rows==1 else 18)
        p=dict(verdict='PROVED',kernel_symbol=sym,grid=block*groups,dispatches=1,block_size=block,hw_sha256=sha(hw),hsaco_sha256=sha(obj),ram_proposal=dict(model='ds41_iq1m_tp3',proposal=json.loads((src/'proofs'/slug/'p.json').read_text())))
        path=Path('tmp')/(sym+'.json'); path.write_text(json.dumps(p))
        out=sp.run(['python3',gate/'tools/iron_rule_compiler_gate.py','--proposal',path,'--hw',hw,'--hsaco',obj,'--actual-block',str(block),'--actual-grid',str(block*groups),'--actual-dispatches','1'],capture_output=True,text=True)
        path.with_suffix('.result').write_text(out.stdout+out.stderr)
        res=json.loads(out.stdout); print(sym,block,res['verdict'],res.get('drift_items'),flush=True)
        if out.returncode or res['verdict']!='VERIFIED_1TO1':raise SystemExit(1)
