import tempfile
import unittest
from pathlib import Path

from engine import critpath as c

PATH = '''steps=1 step=100 us
   500.0 us   12.5%  kernel r0 dense_q5k_row1
   300.0 us    7.2%  kernel rP dense_q5k_row1
   200.0 us    7.0%  parallel launch
   100.0 us    6.2%  kernel r0 down_m6_iq1s [routed]
    40.0 us    1.0%  host: enqueue to launch
'''
TABLE = '| Block | 1 row, pos 16 | 6 rows, pos 16 | 1 row, pos 1200 | 6 rows, pos 1200 |\n|---|---:|---:|---:|---:|\n| host | 7 | 8 | 9 | 10 |\n'


def part(block, delta=10, layers=40, op='dense'):
    return dict(op=op, layers=layers, delta_us=delta, block=block)


class Crit(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        for pos, m in c.CASES:
            (self.d/f'pos{pos}_m{m}.txt').write_text(PATH)
        (self.d/'D.md').write_text(TABLE)
        self.data = c.load(self.d, self.d/'D.md')

    def judge(self, *parts, rows=1, saved=None):
        return c.judge(dict(rows=rows, parts=list(parts), step_us_saved=sum(p['layers']*p['delta_us'] for p in parts) if saved is None else saved), self.data)

    def test_shares(self):
        self.assertEqual(c.share(self.data, ['dense_q5k_row1'], (16, 1)), 800)
        self.assertEqual(c.share(self.data, ['down_*'], (16, 1)), 100)
        self.assertEqual(c.share(self.data, ['down_m6_iq1s [routed]', 'host'], (16, 1)), 140)
        self.assertEqual(c.share(self.data, ['Host'], (16, 6)), 8)

    def test_credit_is_limited(self):
        e, _, credit = self.judge(part('dense_q5k_row1'))
        self.assertEqual((e, credit[16, 1]), ([], 400))
        e, _, credit = self.judge(part('dense_q5k_row1', 30))
        self.assertTrue(any('claims' in x for x in e))
        self.assertEqual(credit[16, 1], 800)

    def test_two_parts_of_one_block_do_not_count_it_twice(self):
        _, _, credit = self.judge(part('dense_q5k_row1', 15), part('dense_q5k_row1', 15))
        self.assertEqual(credit[16, 1], 800)

    def test_refusals(self):
        for p in (dict(op='dense', layers=40, delta_us=1), part('csa_hidden'), part('parallel launch'), part('d*'),
                  part('dense_q5k_row1', op='down')):
            self.assertTrue(self.judge(p)[0], p)

    def test_missing_path_refuses(self):
        (self.d/'pos16_m1.txt').unlink()
        with self.assertRaises(ValueError):
            c.load(self.d, self.d/'D.md')

    def test_real_files(self):
        data = c.load()
        self.assertGreater(c.share(data, ['dense_q5k_m6'], (16, 6)), 1000)
        self.assertTrue(data[1])
