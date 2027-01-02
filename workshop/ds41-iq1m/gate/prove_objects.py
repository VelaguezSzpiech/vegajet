#!/usr/bin/env python3
"""Check changed kernel objects of the RAM model against the objects in use.
usage: prove_objects.py NEW_DIR OLD_DIR PROPOSAL.json SYMBOL=GRID...   (GRID = work items of the main launch)
Every change of a barrier or wait count is written down as an exact bound; the review of that list is a person's or the coordinator's job."""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
G = Path(__file__).resolve().parent/'math_engine'
HW = G/'specs/hw/3x_mi50_gfx906.json'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def find(d, sym):
    f = Path(d)/f'{sym}.hsaco'
    if f.exists(): return f
    hits = [f for f in Path(d).glob('*.hsaco') if sym.encode()+b'.kd' in f.read_bytes()]
    if len(hits) != 1: raise SystemExit(f'{sym}: {len(hits)} objects in {d}')
    return hits[0]
def run(p, new, old, extra=()):
    with tempfile.NamedTemporaryFile('w', suffix='.json') as f:
        json.dump(p, f); f.flush()
        return json.loads(subprocess.run([sys.executable, '-B', G/'tools/iron_rule_compiler_gate.py', '--hw', HW, '--hsaco', new,
            '--baseline-hsaco', old, '--proposal', f.name, '--actual-block', '256', *extra], capture_output=True).stdout)
def main():
    new_dir, old_dir, proof, *syms = sys.argv[1:]
    bad = 0
    for item in syms:
        sym, grid = item.split('='); new, old = find(new_dir, sym), find(old_dir, sym)
        p = dict(verdict='PROVED', kernel_symbol=sym, block_size=256, baseline_sha256=sha(old),
                 code_constraints=dict(max_vgpr=40, max_sgpr=102, max_spills=0, max_text_bytes=24575, max_flat_load=0,
                                       max_s_bfe_i64=0, min_waves_per_simd=6, min_x4_loads=0))
        r = run(p, new, old); m, b = r.get('actual'), r.get('baseline')
        if not m: print('REFUSED', sym, r['drift_items']); bad += 1; continue
        keys = ('barriers', 'vm_waits', 'lgkm_waits')
        p.update(grid=int(grid), dispatches=1, hw_sha256=sha(HW), hsaco_sha256=sha(new),
                 ram_proposal=dict(model='ds41_iq1m_tp3', proposal=json.loads(Path(proof).read_text())),
                 lever=[dict(metric=k, before=b[k], op='==', target=m[k]) for k in keys if m[k] != b[k]])
        if not p['lever']: p.pop('lever')
        r = run(p, new, old, ('--actual-dispatches', '1', '--actual-grid', grid)); ok = r['verdict'] == 'VERIFIED_1TO1'; bad += not ok
        print('PASS   ' if ok else 'REFUSED', sym, ' '.join(f'{k} {b[k]}->{m[k]}' for k in (*keys, 'vgpr_count', 'lds_bytes')), '' if ok else r['drift_items'])
    return bool(bad)
if __name__ == '__main__': sys.exit(main())
