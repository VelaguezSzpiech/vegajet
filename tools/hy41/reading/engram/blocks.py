# SPDX-License-Identifier: AGPL-3.0-only
"""Paired physical submissions and host intervals, no model execution."""
import json
from pathlib import Path
import random
from statistics import median, mean
import subprocess
import sys

assets = json.loads(Path(sys.argv[1]).read_text())['files'][:3]
assert len(assets) == 3


def verify():
    for item in assets:
        s = Path(item['file']).stat()
        assert [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino] == item['stat']


def run(block, index, mode, seed):
    verify()
    name = f'{block}-{index}-{mode}.log'
    with open(name, 'x') as out:
        subprocess.run(['./'+mode, *[x['file'] for x in assets], str(seed)],
                       check=True, stdout=out, stderr=subprocess.STDOUT, timeout=90)
    lines = Path(name).read_text().splitlines()
    assert 'PASS edges' in lines and f'grouped={int(mode=="B")}' in lines[0]
    assert sum(line.startswith('prompt ') for line in lines) == 2
    assert lines[-1].startswith('PASS digest=')
    stats = {line.split()[0]: dict(x.split('=') for x in line.split()[1:])
             for line in lines if line.split()[0] in ('source','copy','map','stress','PASS') and '=' in line}
    groups = [stats[k] for k in ('source','copy','map')]
    def total(key):
        return sum(float(row[key]) for row in groups)
    result = dict(name=name, seed=seed, mode=mode, **stats['PASS'],
                  sqes=int(total('sqes')), unique=int(total('unique')), bytes=int(total('bytes')),
                  stress=int(stats['stress']['sqes']), wait_us=total('wait_us'),
                  host_us=sum(total(k) for k in ('lookup_us','wait_us','decode_us')))
    print(json.dumps(result), flush=True)
    return result


rng = random.Random(1229)
orders = ['ABA','BAB','ABA','BAB','ABA']
rng.shuffle(orders)
ratios = []
for i, (seed, order) in enumerate(zip([1229,2633,3497,65536,190464], orders)):
    rows = [run(i,j,m,seed) for j,m in enumerate(order)]
    assert len({r['digest'] for r in rows}) == len({r['unique'] for r in rows}) == 1
    def avg(mode, key):
        return mean(r[key] for r in rows if r['mode'] == mode)
    ratios.append(avg('B','host_us') / avg('A','host_us'))
    print('block',seed,order,'B/A',round(ratios[-1],5),'sqes',avg('A','sqes'),avg('B','sqes'))
verify()
boot = sorted(median(rng.choices(ratios,k=len(ratios))) for _ in range(10000))
print('PASS median host B/A', median(ratios), 'block bootstrap 95%',boot[249],boot[9749])
