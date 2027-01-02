# SPDX-License-Identifier: AGPL-3.0-only
from io import StringIO
import unittest

from compare import compare, read_trace


TRACE = """HY41V2 BEGIN case=ask-test input=9e8ce949b54dc399 prompt=2633 context=262144 budget=2 kv=8 drafts=0 reused=0 source=miss cache=off reset=0 detail=0
HY41V2 READER case=ask-test at=2633 id=42 r0=40000000:42 r1=40000000:40322 r2=3f800000:80577
HY41V2 ROW case=ask-test at=2633 id=42 r0=40000000:42 r1=40000000:40322 r2=3f800000:80577
HY41V2 ROW case=ask-test at=2634 id=80577 r0=40000000:42 r1=40000000:40322 r2=40400000:80577
HY41V2 END case=ask-test count=2 reason=length offered=0 taken=0
"""


def load(text=TRACE):
    return read_trace(StringIO(text))['ask-test']


def detailed():
    lines = []
    for line in TRACE.splitlines():
        lines.append(line.replace('detail=0','detail=1'))
        if 'id=42' not in line:
            continue
        phase = 'reader' if 'READER' in line else 'verify'
        for c in range(3):
            meta = f'case=ask-test phase={phase} at=2632 rank={c}'
            for l in range(42):
                hashes = ' '.join(f'{key}={0:016x}' for key in ('data','raw','key','screen'))
                lines.append(f'HY41V2 TILE {meta} layer={l} {hashes}')
            pools = [*range(511),658]
            for i in range(0,512,32):
                ids = ','.join(map(str,pools[i:i+32]))
                lines.append(f'HY41V2 SELECT {meta} layer=41 offset={i} ids={ids}')
    return '\n'.join(lines)+'\n'


class Comparison(unittest.TestCase):
    def test_matched(self):
        self.assertTrue(compare(load(),load(),True)['diagnostic_match'])

    def test_nonwinner(self):
        changed = load(TRACE.replace('r1=40000000:40322 r2=404', 'r1=40000001:40322 r2=404'))
        v = compare(load(), changed)
        self.assertTrue(v['ids_equal'])
        self.assertFalse(v['bits_equal'])
        self.assertEqual((v['first_difference']['position'],v['first_difference']['rank']),(2634,1))

    def test_first_winner(self):
        changed = load(TRACE.replace('id=80577','id=80578').replace('40400000:80577','40400000:80578'))
        self.assertFalse(compare(load(), changed)['ids_equal'])

    def test_invalid(self):
        for old,new in (('at=2634','at=2635'),('count=2','count=1'), ('count=2','count=2 count=2'),
                        ('r2=40400000','r2=7f800000'), ('r2=40400000','r2=ff800000'),
                        ('r2=40400000','r2=ffc01234'), ('r2=40400000','r2=40000000'),
                        ('r1=40000000:40322','r1=40000000:40319'),
                        ('taken=0','taken=1'), ('reason=length','reason=cancelled'),
                        ('offered=0','offered=1'), ('budget=2','budget=3'),
                        ('reused=0 source=miss','reused=64 source=live'),
                        ('detail=0','detail=1'), ('HY41V2 ROW','HY41V2 LOST')):
            with self.subTest(old=old,new=new), self.assertRaises(ValueError):
                load(TRACE.replace(old,new))
        for bad in ('', TRACE[:-1], TRACE+TRACE, TRACE.split('HY41V2 END')[0]):
            with self.assertRaises(ValueError):
                load(bad)

    def test_live_miss_is_not_off(self):
        with self.assertRaises(ValueError):
            compare(load(),load(TRACE.replace('cache=off','cache=live')),True)

    def test_cross_mode(self):
        modified = load(TRACE.replace('drafts=0','drafts=1').replace('offered=0','offered=3'))
        self.assertTrue(compare(load(),modified)['commits_match'])
        with self.assertRaises(ValueError):
            compare(load(),modified,True)
        for old,new in (('kv=8','kv=5'), ('262144','1048576'), ('9e8ce9','9e8ce8')):
            with self.assertRaises(ValueError):
                compare(load(),load(TRACE.replace(old,new)))

    def test_reader(self):
        reader = load(TRACE.replace('3f800000','3f800001',1))
        v = compare(load(),reader)
        self.assertTrue(v['commits_match'])
        self.assertFalse(v['reader_equal'])
        self.assertFalse(v['diagnostic_match'])

    def test_detail(self):
        full = detailed()
        a = load(full)
        self.assertEqual(compare(a,a)['common_tiles'],252)
        b = load(full.replace('screen=0','screen=1',1))
        v = compare(a,b)
        self.assertEqual(v['first_tile_difference'],dict(phase='reader',layer=0,rank=0,fields=['screen']))
        self.assertFalse(v['diagnostic_match'])
        changed = load(full.replace('ids=0,1,2,','ids=1,0,2,'))
        self.assertEqual(compare(a,changed)['first_selection_difference']['index'],0)
        for old,new in (('ids=0,1,2,','ids=1,0,2,'),('ids=0,1,2,','ids=1,1,2,'),
                        ('510,658','510,659'),('offset=32','offset=64'),
                        ('layer=41 offset','layer=42 offset'),('layer=1 data','layer=0 data')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                load(full.replace(old,new,1))


if __name__ == '__main__':
    unittest.main()
