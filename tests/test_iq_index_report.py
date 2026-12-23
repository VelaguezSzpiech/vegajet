import unittest
import iq_index_report as probe


def sample(variant='distributed', mri=True):
    lines = [f'index variant --{variant}', 'MEASURED old/new score, mask and ids bit identical n=1048575']
    lines += [f'MEASURED index append n={n} us=4' for n in probe.SIZES]
    stamps = []
    for n, layer, rep in probe.schedule():
        wall = 100 if rep == 0 else rep+7
        lines.append(f'MEASURED device index n={n} layer={layer} first=1 last=512 card_us={wall} rep={rep}')
        stamps += [f'0 0 {layer} idx_score 100 4', f'0 0 {layer} idx_select 50 2']
        if variant != 'tp3' and layer == 20 and n >= 32768:
            stamps.append('0 0 20 idx_pack 25 1')
    if mri:
        lines += stamps
    lines += [f'MEASURED stats_{i} evicted_ms=0' for i in range(3)]
    return '\n'.join(lines+['index probe PASS', ''])


class Report(unittest.TestCase):
    def test_summary(self):
        for variant in ('tp3', 'compact', 'radix', 'distributed'):
            for mri in (True, False):
                result = probe.report(sample(variant, mri))
                self.assertIn('us/token=90.00', result)
                self.assertEqual('score select pack' in result, mri)
                if variant != 'tp3' and mri:
                    self.assertIn('1048576 20 100.00 10.00 4.00 2.00 1.00', result)

    def test_reject(self):
        for marker in ('idx_pack', 'idx_select', 'MEASURED stats_1', 'rep=3', 'index append',
                       'bit identical', 'index probe PASS'):
            with self.assertRaises(ValueError):
                probe.report(sample().replace(marker, 'missing', 1))
        with self.assertRaises(ValueError):
            probe.report(sample().replace('evicted_ms=0', 'evicted_ms=1', 1))
        with self.assertRaises(ValueError):
            probe.report(sample()+sample())


if __name__ == '__main__':
    unittest.main()
