"""The compiler gate accepts a changed kernel of the RAM model only with a recomputed ram-prove proof."""
import copy, hashlib, json, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parents[1]
NAME = 'vj_ds41_iq1m_gu_m1_f32_iq1s'
NEW, OLD = WORK/f'astra/work/wave23/{NAME}.hsaco', WORK/f'main/work/hs23/{NAME}.hsaco'
HW = ROOT/'specs/hw/3x_mi50_gfx906.json'
GRID = 256*96*6  # 768 rows of 8 per group, six slots
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(p, new=NEW, extra=('--actual-dispatches', '1', '--actual-grid', str(GRID))):
    with tempfile.NamedTemporaryFile('w', suffix='.json') as f:
        json.dump(p, f); f.flush()
        r = subprocess.run([sys.executable, '-B', ROOT/'tools/iron_rule_compiler_gate.py', '--hw', HW, '--hsaco', new,
                            '--baseline-hsaco', OLD, '--proposal', f.name, '--actual-block', '256', *extra], capture_output=True)
    return json.loads(r.stdout)

@unittest.skipUnless(NEW.exists() and OLD.exists(), 'kernel objects not here')
class T(unittest.TestCase):
    def setUp(self):
        static = json.loads((WORK/f'astra/work/wave23/{NAME}.json').read_text())
        probe = run(static, extra=())
        m, b = probe['actual'], probe['baseline']
        self.p = dict(verdict='PROVED', kernel_symbol=NAME, block_size=256, grid=GRID, dispatches=1,
                      hw_sha256=sha(HW), hsaco_sha256=sha(NEW), baseline_sha256=sha(OLD),
                      code_constraints=static['code_constraints'],
                      lever=[dict(metric=k, before=b[k], op='==', target=m[k])
                             for k in ('barriers', 'vm_waits', 'lgkm_waits') if m[k] != b[k]],
                      ram_proposal=dict(model='ds41_iq1m_tp3',
                                        proposal=json.loads((WORK/'astra/src/proofs/iq-wave-x/p.json').read_text())))
    def test_accepts(self):
        r = run(self.p); self.assertEqual(r['verdict'], 'VERIFIED_1TO1', r['drift_items'])
        self.assertEqual(r['proof_source'], 'recomputed'); self.assertFalse(r['promotion_authorized'])
    def refuse(self, change, text=''):
        p = copy.deepcopy(self.p); change(p); r = run(p)
        self.assertEqual(r['verdict'], 'COMPILER_DRIFT'); self.assertIn(text, json.dumps(r['drift_items']))
    def test_refuses(self):
        q = lambda p: p['ram_proposal']['proposal']
        self.refuse(lambda p: q(p)['after'].update(layer_overhead_us=766.5), 'not approved')
        self.refuse(lambda p: q(p)['evidence']['layer_overhead_us'].update(label='ESTIMATE'), 'not approved')
        self.refuse(lambda p: p['ram_proposal'].update(model='ds41_giga_fitq_tp3'))
        self.refuse(lambda p: p['ram_proposal'].update(verdict='PROVED'), 'exactly model and proposal')
        self.refuse(lambda p: p.pop('ram_proposal'), 'proof_bound_sync_change')
        self.refuse(lambda p: p.pop('hsaco_sha256'), 'proof_bound_sync_change')
        self.refuse(lambda p: p.update(hsaco_sha256='0'*64), 'hsaco_sha256')
        self.refuse(lambda p: p['lever'].pop(), 'baseline')
        self.refuse(lambda p: p.pop('grid'), 'actual grid')
if __name__ == '__main__':
    unittest.main()
