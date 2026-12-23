# SPDX-License-Identifier: AGPL-3.0-only
"""CPU protocol test. No speed interpretation for these fabricated expert ids."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from ram_survey import PHASES, prepare, replay, sizes


def test(root,allocation,rule):
    with (root/'control').open('w') as f:
        for l,b in enumerate(sizes(allocation)):
            for e in range(384):
                print(l,e,b,int((l*10+e)%384<275),file=f)
    (root/'ids').write_text('0\n'*8)
    for fn in ('ffn.f32','logits.f32','delta.f32'):
        (root/fn).touch()
    def capture(test_id):
        counts = Counter()
        with (root/'all.trace').open('w') as trace,(root/'segments').open('w') as segments:
            for i,name in enumerate(PHASES):
                print(name,i*8,8,file=segments)
                base = (0,0,350,360,test_id,372)[i]
                for t in range(8):
                    for l in range(40):
                        ids = list(range(base,base+6))
                        counts.update((l,e) for e in ids)
                        if i:
                            print(i*8+t,l,*ids,file=trace)
        with (root/'counts').open('w') as f:
            for l in range(40):
                for e in range(384):
                    print(l,e,counts[l,e],file=f)
    def run(out):
        prepare(root,root/out,allocation,root/'control')
    capture(350)
    run('a')
    capture(366)
    run('b')
    assert (root/'a/use.place').read_bytes()==(root/'b/use.place').read_bytes()
    assert (root/'b/text/trace').read_text().splitlines()[0]=='0 0 0 1 2 3 4 5'
    data = json.loads((root/'b/test-code/after.json').read_text())
    assert all(len(row)==275 and 350 in row and 360 in row and 366 not in row for row in data['placement'])
    if rule:
        replay(root/'b',rule)
    with (root/'all.trace').open('a') as f:
        print(48,0,1,2,3,4,5,6,file=f)
    try:
        run('c')
        raise AssertionError('trailing trace')
    except ValueError:
        pass
    capture(366)
    lines = (root/'all.trace').read_text().splitlines()
    lines[12]=lines[13]
    (root/'all.trace').write_text('\n'.join(lines)+'\n')
    try:
        run('d')
        raise AssertionError('wrong layer')
    except ValueError:
        pass


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp),Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)
    print('PASS synthetic survey split and placement independence')
