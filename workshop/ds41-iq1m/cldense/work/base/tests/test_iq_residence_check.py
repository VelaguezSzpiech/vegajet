import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from iq_residence_check import check


def fixture():
    for pos in (16, 1200):
        for m in (1, 6):
            for i, mask in enumerate(('0x4000', '0x0', '0x10014000')):
                k = f'm={m} pos={pos} arm={i}'
                yield f'ARM LAUNCHES {k} checked=900 twins={0 if i == 1 else 900}'
                for kind in ('window', 'expert', 'expert_set', 'shared_weight', 'selection'):
                    yield f'NO_DIFF {k} base=1 {kind}'
                for phase in ('PRECHECK', 'MEASURED'):
                    yield f'{phase} EXACT {k} window rows={40*m} PASS'
                    for row in range(m):
                        yield f'LOGITS {k} row={row} step=0123456789abcdef single=1123456789abcdef'
                yield f'COLD_REPLAY {k} equal=1'
                yield f'CONTROL {k} none=1 first=1 replay=1'
                yield f'MEASURED ARM {k} opt={mask} reps=20 equal 5/5 tokens_differ=0'
                yield f'RAW ARM {k} opt={mask}' + ' 12.5'*20
    for rank in range(3):
        yield f'MEASURED stats_{rank} evicted_ms=0'
    yield 'prefill comparison PASS'


class ResidenceTest(unittest.TestCase):
    def test_receipt(self):
        log = '\n'.join(fixture())
        check(log.splitlines())
        for old, new in [('twins=900', 'twins=0'), ('0x10014000', '0x4000'),
                         ('step=0', 'step=1'), ('NO_DIFF', 'FIRST_DIFF'),
                         ('shared_weight', 'expert'), ('evicted_ms=0', 'evicted_ms=1'),
                         ('PRECHECK EXACT', 'missing'), ('equal 5/5', 'equal 4/5'),
                         ('prefill comparison PASS', 'CREATE_QUEUE failed\nprefill comparison PASS')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                check(log.replace(old, new, 1).splitlines())


if __name__ == '__main__':
    unittest.main()
