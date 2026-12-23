# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
import io
import unittest
import ram_t1_mri as mri


def trace(peer, resident):
    yield 'pos rank layer op ticks us_including_stamp'
    for layer in range(40):
        for rank in range(3):
            tags = ['empty'] + mri.ATTN + mri.FFN
            if peer and rank == 0:
                tags += ['a_pre', 'f_pre', 'a_download', 'f_download', 'qa', 'kv', 'router', 'attn_post']
                if layer not in (0, 1, 14):
                    tags.append('ffn_post')
                if layer in (0, 1, 14) or not resident:
                    tags.append('a_upload')
                if not resident:
                    tags.append('f_upload')
                if layer not in (2, 8, 14, 20, 24, 28, 32, 36):
                    tags.append('prepare')
                if layer in (2, 8, 14, 20):
                    tags.append('comp_value')
                if layer in (2, 8, 14):
                    tags.append('comp_gate')
            for tag in tags:
                yield f'0 {rank} {layer} {tag} {25 if tag == "empty" else 1025} unused'


class HcMri(unittest.TestCase):
    def test_splits(self):
        for peer, resident in [(False, False), (True, False), (True, True)]:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                mri.report(trace(peer, resident))
            values = {row[0]:row[1:] for row in map(str.split, out.getvalue().splitlines())}
            self.assertEqual('a_pre' in values, peer)
            if peer:
                self.assertEqual(values['a_upload'], ['3.00' if resident else '40.00', '0.00', '0.00'])
                self.assertEqual(values['ffn_post'], ['37.00', '0.00', '0.00'])
                self.assertEqual(values['comp_gate'], ['3.00', '0.00', '0.00'])
                self.assertEqual(values['prepare'], ['32.00', '0.00', '0.00'])

    def test_combined(self):
        data = [s.replace(' qa ', ' qa_kv ') for s in trace(True, False) if ' kv ' not in s]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            mri.report(iter(data))
        self.assertIn('qa_kv', out.getvalue())
        for bad in ['qa', 'kv']:
            with self.assertRaises(ValueError):
                mri.report(iter(data+[f'0 0 7 {bad} 200 unused']))

    def test_long(self):
        data = list(trace(True, False))
        late = data[:1] + [str(p)+s[1:] for p in range(1000, 1008) for s in data[1:]]
        with contextlib.redirect_stdout(io.StringIO()):
            mri.report(iter(late))
        for p in (1000, 1004, 1007):
            with self.assertRaises(ValueError):
                mri.report(s for s in late if not s.startswith(str(p)+' '))

    def test_faults(self):
        data = list(trace(True, True))
        for bad in ['0 0 1 ffn_post', '0 1 4 a_pre', '0 0 0 f_upload', '0 0 2 kv']:
            with self.assertRaises(ValueError):
                mri.report(iter(data+[bad+' 200 unused']))
        for omit in ['0 0 39 prepare', '0 0 14 a_upload', '0 0 2 comp_gate', '0 0 5 router', '0 1 5 csa']:
            with self.assertRaises(ValueError):
                mri.report(s for s in data if not s.startswith(omit+' '))


if __name__ == '__main__':
    unittest.main()
