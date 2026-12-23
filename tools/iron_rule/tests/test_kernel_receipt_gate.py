import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import kernel_receipt_gate as g

ALT = [dict(first=f, old=24., new=n) for f, n in (('old', 15.), ('new', 15.), ('old', 15.), ('new', 15.))]

class T(unittest.TestCase):
    def test_half_wave_descriptor_refused(self):
        s = 'const uint32_t tid = threadIdx.x;\nconst uint32_t hw = tid >> 5;\nconst uint32_t is_up = hw & 1u;\nauto rs = make_srd(is_up ? a.up : a.gate);'
        self.assertTrue(g.source_errors(s))
    def test_wave_and_group_descriptors_pass(self):
        s = 'const uint32_t tid = threadIdx.x;\nconst uint32_t up = __builtin_amdgcn_readfirstlane(tid >> 9), wg = blockIdx.x;\nconst uint32_t w = tid >> 6;\nconst bool kv = wg >= 20;\nauto r = make_srd(up ? a : b); auto q = tb_make_srd(kv ? c : d); auto z = make_srd(w ? a : b);'
        self.assertEqual(g.source_errors(s), [])
    def test_same_name_in_other_function(self):
        s = 'extern "C" void a() {\nconst unsigned row = blockIdx.x; auto r = make_srd(p + row);\n}\nextern "C" void b() {\nconst unsigned row = threadIdx.x >> 5;\n}\n'
        self.assertEqual(g.source_errors(s), [])
        self.assertTrue(g.source_errors(s.replace('unsigned row = blockIdx.x', 'unsigned row = threadIdx.x')))
    def test_comment_ignored(self):
        self.assertEqual(g.source_errors('// make_srd(threadIdx.x)\n'), [])
    def test_receipt(self):
        self.assertEqual(g.receipt_errors(dict(bit_exact=True), ALT), [])
        self.assertTrue(g.receipt_errors(dict(bit_exact=False), ALT))
        self.assertTrue(g.receipt_errors(dict(bit_exact=True), ALT[:1]*4))
        self.assertTrue(g.receipt_errors(dict(bit_exact=True), [dict(r, new=27.) for r in ALT]))
        self.assertTrue(g.receipt_errors({}, []))
    def test_engine(self):
        r = lambda ms, v='PASS': dict(verdict=v, results=[dict(name='Prose', decode_ms=ms * 10, completion_tokens=10)])
        self.assertEqual(g.engine_errors([r(15.4), r(15.5)], r(14.9))[0], [])
        self.assertTrue(g.engine_errors([r(15.4)], r(14.9))[0])
        self.assertTrue(g.engine_errors([r(15.2), r(15.6)], r(15.1))[0])
        self.assertTrue(g.engine_errors([r(15.4), r(15.5)], r(14.9, 'FAIL'))[0])
    def test_launch(self):
        m = '# list\nvj_a stream\nvj_b_v2 tiled 60\n'
        self.assertEqual(g.launch_errors(m, ['vj_a', 'vj_b_v2'], 2, 1), [])
        self.assertTrue(g.launch_errors(m, ['vj_b'], 2, 1))
        self.assertTrue(g.launch_errors(m, ['vj_a'], 1, 2))

if __name__ == '__main__':
    unittest.main()
