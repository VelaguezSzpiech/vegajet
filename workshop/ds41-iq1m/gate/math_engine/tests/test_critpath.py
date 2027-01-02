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

    def test_parallel_credit_needs_matching_predecessor(self):
        d = self.data[0][16, 1]
        del d['parallel launch']
        d['parallel launch dense_q5k_row1 -> hc_mix_m6 busy'] = 120
        d['parallel launch dense_q5k_row1 -> hc_mix_m6 tail'] = 10
        d['parallel launch gtt_pub_m6 -> kfd_memcpy_u32 busy'] = 70
        self.assertEqual(c.share(self.data, ['dense_q5k_row1'], (16, 1)), 800)
        self.data[0][1200, 1] = d.copy()
        blocks = ['dense_q5k_row1', 'parallel launch']
        self.assertEqual(c.share(self.data, blocks, (16, 1)), 920)
        self.assertEqual(c.share(self.data, ['host', 'parallel launch'], (16, 1)), 40)
        self.assertTrue(self.judge(part(blocks, 24))[0])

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

    def test_routed_copy_is_not_router_credit(self):
        table = self.d/'D.md'
        table.write_text(TABLE + '| router and bf16 | 904 | 1946 | 1432 | 2614 |\n')
        with (self.d/'pos16_m1.txt').open('a') as f:
            f.write(' 480.4 us  3.5%  kernel r0 bf16_k4_m6\n'
                    ' 416.1 us  3.0%  kernel r0 kfd_memcpy_u32 [routed]\n')
        data = c.load(self.d, table)
        self.assertEqual(c.share(data, ['router and bf16'], (16, 1)), 480.4)

    def test_missing_path_refuses(self):
        (self.d/'pos16_m1.txt').unlink()
        with self.assertRaises(ValueError):
            c.load(self.d, self.d/'D.md')

    def test_real_files(self):
        data = c.load()
        self.assertGreater(c.share(data, ['dense_q5k_m6'], (16, 6)), 1000)
        self.assertTrue(data[1])


class PromptPath(unittest.TestCase):
    """A prompt proof is judged on the prompt's path only, in us per six input tokens (prompt time / 200)."""
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        for pos, m in c.CASES:
            (self.d/f'pos{pos}_m{m}.txt').write_text(PATH)
        (self.d/'D.md').write_text(TABLE)

    def judge(self, block, us, rows=6, path='prompt', file=True, op='x'):
        if file:
            (self.d/c.PROMPT_FILE).write_text('  40000.0 us   1.0%  kernel rP copy\n  20000.0 us   1.0%  kernel rP dn_iq1s_k16\n   6000.0 us   1.0%  host experts\n   2000.0 us   1.0%  host index\n')
        impact = dict(rows=rows, path=path, parts=[dict(op=op, layers=1, delta_us=us, block=block)], step_us_saved=us)
        if path is None:
            del impact['path']
        return c.judge(impact, c.load(self.d, self.d/'D.md'))

    def test_unit_and_limit(self):
        e, _, credit = self.judge(['copy'], 200)
        self.assertEqual((e, credit), ([], {c.PROMPT: 200}))
        self.assertTrue(self.judge(['copy'], 260)[0])
        self.assertEqual(self.judge(['host*'], 40)[2], {c.PROMPT: 40})
        self.assertEqual(self.judge(['dn_iq1s_k16'], 100, op='down')[0], [])

    def test_paths_do_not_mix(self):
        self.assertTrue(self.judge(['dense_q5k_row1'], 10)[0])          # decode kernel in a prompt proof
        self.assertTrue(self.judge(['copy'], 10, path=None)[0])         # prompt kernel in a step proof
        self.assertTrue(self.judge(['Host'], 10)[0])                    # row of the decode table

    def test_refused_without_data_or_rows(self):
        self.assertTrue(self.judge(['copy'], 10, file=False)[0])
        self.assertTrue(self.judge(['copy'], 10, rows=1)[0])
        self.assertTrue(self.judge(['copy'], 10, path='other')[0])



class FarPath(unittest.TestCase):
    """Long context: judged on the named position alone, and nothing changes for every other proof."""
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        for pos, m in c.CASES:
            (self.d/f'pos{pos}_m{m}.txt').write_text(PATH)
        (self.d/'D.md').write_text(TABLE)
        self.before = c.load(self.d, self.d/'D.md')
        (self.d/'pos262144_m6.txt').write_text(PATH + ' 6500.0 us  15.0%  kernel r0 wave_score\n 1800.0 us   4.0%  untraced: prebuilt launches\n')
        self.data = c.load(self.d, self.d/'D.md')

    def judge(self, block, us, data=None, rows=6, **more):
        return c.judge(dict(rows=rows, parts=[dict(op='x', layers=1, delta_us=us, block=block)], step_us_saved=us, **more), data or self.data)

    def test_limit_of_the_named_position(self):
        e, _, credit = self.judge(['wave_score'], 4000, position=262144)
        self.assertEqual((e, credit), ([], {(262144, 6): 4000}))
        self.assertTrue(self.judge(['wave_score'], 7000, position=262144)[0])
        self.assertTrue(self.judge(['dense_q5k_row1'], 900, position=262144)[0])

    def test_other_proofs_see_nothing_of_it(self):
        self.assertTrue(self.judge(['wave_score'], 10)[0])
        for b, us in ((['dense_q5k_row1'], 400), (['dense_q5k_row1'], 900), (['Host'], 8), (['host'], 40), (['down_*'], 100)):
            self.assertEqual(self.judge(b, us), self.judge(b, us, self.before))
        self.assertEqual(self.data[1], self.before[1])

    def test_refusals(self):
        for pos in (1048000, 1200, 300000, '262144', None, True):      # no file, not a far position, wrong type
            self.assertTrue(self.judge(['wave_score'], 10, position=pos)[0], pos)
        self.assertTrue(self.judge(['wave_score'], 10, rows=1, position=262144)[0])
        self.assertTrue(self.judge(['wave_score'], 10, position=262144, path='prompt')[0])
        self.assertTrue(self.judge(['Host'], 5, position=262144)[0])   # row of the table for 16 and 1,200
