#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
from io import StringIO
import unittest

from compare_slots import verify
from test_compare import TRACE, detailed


def fixture(width, detail=False, near=False):
    serial = []
    for m in range(width):
        t = detailed() if detail else TRACE
        t = t.replace('ask-test', f'case-{m}').replace('9e8ce949b54dc399', f'{m + 1:016x}')
        t = t.replace('id=42 ', f'id={42 + m} ').replace(':42 ', f':{42 + m} ')
        if near:
            t = t.replace('2633', '2000').replace('2634', '2001')
            t = ''.join(l for l in t.splitlines(True) if 'READER' not in l)
        serial.append(t)
    items = [s.splitlines() for s in serial]
    lines = [f'PRIVATE_MODE slots={width} replicated=1 draft_loaded=1 speculation=0 serving=0']
    lines.extend(q.pop(0) for q in items)
    length = 2000 if near else 2633
    if not near:
        for m in reversed(range(width)):
            lines.append(items[m].pop(0))
            while 'phase=reader' in items[m][0]:
                lines.append(items[m].pop(0))
            lines.append(f'PRIVATE_PREFILL row={m} tokens=2633 prompt_us=100 copied={int(m != 0)}')
    for _ in range(2):
        for q in items:
            lines.append(q.pop(0))
            while 'phase=verify' in q[0]:
                lines.append(q.pop(0))
    lines += [f'PRIVATE_BATCH slots={width} context=262144 format=0 target_only=1 prefill_serial={int(not near)} '
              'common_steps=2 first_us=100.000 last_us=200.000',
              f'PRIVATE_STEP i=0 slots={width} start_us=50.000 end_us=100.000',
              f'PRIVATE_STEP i=1 slots={width} start_us=101.000 end_us=200.000']
    for m, q in enumerate(items):
        lines += [q.pop(0), f'PRIVATE_RESULT case=case-{m} slot={m} prompt={length} count=2 ids={42 + m},80577']
    return '\n'.join(lines) + '\n', serial


def run(batch, serial):
    return verify(StringIO(batch), [StringIO(s) for s in serial])


class Slots(unittest.TestCase):
    def test_interleaved(self):
        for width in (2, 3, 4):
            for detail, near in ((False, False), (True, False), (False, True)):
                batch, serial = fixture(width, detail, near)
                data = run(batch, reversed(serial))
                self.assertEqual(data['completed_rows'], 2 * width)
                self.assertFalse(data['device_certification'])

    def test_refusals(self):
        batch, controls = fixture(4)
        lines = batch.splitlines(True)
        idx = [j for j, line in enumerate(lines) if 'HY41V2 ROW' in line]
        ordered = lines.copy()
        for i, j in enumerate(idx):
            ordered[j] = lines[idx[(i % 2) * 4 + i // 2]]
        for damaged in [
            ''.join(ordered),
            batch.replace('start_us=101', 'start_us=99'),
            batch.replace('end_us=200', 'end_us=199'),
            batch.replace('PRIVATE_PREFILL row=2', 'PRIVATE_PREFILL row=0'),
            batch.replace('input=0000000000000002', 'input=0000000000000001'),
            batch.replace('context=262144 format', 'context=1048576 format'),
            batch.replace('reset=0', 'reset=1'),
            batch.replace('drafts=0', 'drafts=1'),
            batch.replace('ids=42,80577', 'ids=43,80577'),
            batch.replace('r1=40000000:40322', 'r1=3f800000:40322'),
            batch.replace('prompt=2633 count=2', 'prompt=2632 count=2'),
            batch.replace('reason=length', 'reason=cancelled'),
            batch.replace('common_steps=2', 'common_steps=1'),
            batch.replace('format=0', 'format=2'),
            batch.replace('PRIVATE_STEP i=1', 'PRIVATE_STEP i=0'),
            batch[:-1],
            ''.join(lines[:-2]),
            batch + batch,
        ]:
            with self.assertRaises(ValueError):
                run(damaged, controls)
        with self.assertRaises(ValueError):
            run(batch, controls[:-1])
        with self.assertRaises(ValueError):
            run(batch, [controls[1], *controls[1:]])

    def test_detailed_corruption(self):
        batch, controls = fixture(2, True)
        with self.assertRaises(ValueError):
            run(batch.replace('key=0000000000000000', 'key=0000000000000001', 1), controls)
        with self.assertRaises(ValueError):
            run(batch.replace('ids=0,1,2', 'ids=1,0,2', 1), controls)


if __name__ == '__main__':
    unittest.main()
