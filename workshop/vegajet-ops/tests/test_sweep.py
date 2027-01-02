"""CPU-only integration tests. All child commands run inside tmp_path."""
from collections import Counter
import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / 'sweep.py'


def cli(tmp_path, *args, error=None):
    p = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=tmp_path,
                       text=True, capture_output=True, timeout=10)
    if error is not None:
        assert p.returncode == 2 and error in p.stderr, p.stderr
        return
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


@pytest.fixture
def fake(tmp_path):
    path = tmp_path / 'fake bench.py'
    path.write_text('''
import sys, json
mode, *specs = sys.argv[1:]
with open(mode + '.log', 'a') as f:
    print(json.dumps(specs), file=f)
for spec in specs:
    params = dict(s.split('=') for s in spec.split())
    exact = True
    if mode == 'coord':
        cases = {'cost': sum((int(x) - i - 1)**2 for i,x in enumerate(params.values()))}
    else:
        x = int(params['K'])
        if mode == 'screen':
            exact = x != 1
            cases = {'a': [9,0,3,2,1,float('nan'),float('inf'),4][x]}
        elif mode == 'score':
            exact = x != 4
            a,b = {0:(20,12),2:(5,9),3:(16,4),4:(1,1)}[x]
            cases = {'shape:4':a, 'shape:8':b}
        elif mode == 'short':
            break
        elif mode == 'mismatch':
            cases = {str(x): 2}
        else:
            cases = {'shape:4': x+1, 'shape:8': 10-x}
    print(json.dumps({'cases':cases, 'exact':exact}))
''')
    return lambda mode: shlex.join([sys.executable, str(path), mode])


def calls(path, mode):
    return list(map(json.loads, (path / (mode + '.log')).read_text().splitlines()))


def test_space_and_cli(tmp_path):
    path = tmp_path / 'space.json'
    rule = 'SPLIT_K * WM <= 64 and (WM != 32 or SPLIT_K % 2 == 0)'
    path.write_text(json.dumps({'params': {'WM':[16,32], 'SPLIT_K':[1,2,4]}, 'constraints':[rule]}))
    a = cli(tmp_path, '--space', path, '--dry-run')
    b = cli(tmp_path, '--param', 'WM=16,32', '--param', 'SPLIT_K=1,2,4,4',
            '--constraint', rule, '--dry-run')
    assert a == b
    assert a['space_size'] == 6
    assert a['candidates'] == ['SPLIT_K=1 WM=16', 'SPLIT_K=2 WM=16',
                               'SPLIT_K=2 WM=32', 'SPLIT_K=4 WM=16']


@pytest.mark.parametrize('expr', ["__import__('os').system('touch bad')", 'True or open("bad")',
                                  'K.__class__', 'K[0]', 'OTHER == 2', 'K ** 99999'])
def test_reject_unsafe(tmp_path, expr):
    cli(tmp_path, '--param', 'K=1', '--constraint', expr, '--dry-run', error='unsafe')
    assert not (tmp_path / 'bad').exists()


def test_dry_run(tmp_path):
    r = cli(tmp_path, '--dry-run', '--param', 'FLAG=off,on', '--param', 'K=1,2,3',
            '--max-configs', 2, '--screen', 'nonexistent', '--score', 'invalid',
            '--emit-dispatch', 'dispatch', '--out', 'report', '--enqueue-flow', 'queue')
    assert r['candidates'] == ['FLAG=off K=1', 'FLAG=off K=2']
    assert r['plan']['screen_batch'] == 16 and r['plan']['score'] == 'invalid'
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('strategy', ['lhs', 'random'])
def test_sample(tmp_path, strategy):
    def sample(seed, limit):
        return cli(tmp_path, '--dry-run', '--strategy', strategy, '--seed', seed,
                   '--param', 'X=1,2,3,4', '--param', 'Y=1,2,3,4,5,6', '--param', 'Z=1,2,3',
                   '--max-configs', limit)['candidates']
    seq = sample(42, 37)
    assert len(set(seq)) == 37
    assert seq == sample(42, 37) != sample(43, 37)
    full = sample(42, 200)
    assert len(set(full)) == len(full) == 72 and full[:37] == seq
    if strategy == 'lhs':
        for i, size in enumerate([4,6,3]):
            counts = Counter(s.split()[i] for s in seq)
            assert len(counts) == size and max(counts.values()) - min(counts.values()) <= 1


def test_coordinate(tmp_path, fake):
    axes = [arg for key in 'ABCD' for arg in ('--param', key + '=0,1,2,3,4,5,6,7')]
    r = cli(tmp_path, *axes, '--strategy', 'coord', '--rounds', 4,
            '--base', 'D=7 B=7', '--screen', fake('coord'), '--screen-batch', 4)
    assert r['base'] == 'A=0 B=7 C=0 D=7'
    assert r['best_spec'] == 'A=1 B=2 C=3 D=4'
    batches = calls(tmp_path, 'coord')
    evaluated = sum(batches, [])
    assert all(len(batch) <= 4 for batch in batches)
    assert len(evaluated) == len(set(evaluated)) < r['space_size'] // 50
    assert r['screened'][0]['mean'] == 0


def test_pipeline(tmp_path, fake):
    flow = tmp_path / 'flow'
    flow.mkdir()
    queue = flow / 'ready.queue.jsonl'
    queue.write_text('{"spec":"old"}')
    r = cli(tmp_path, '--param', 'K=0,1,2,3,4,5,6,7', '--screen', fake('screen'),
            '--screen-batch', 3, '--score', fake('score'), '--top-k', 3,
            '--emit-dispatch', 'table.json', '--out', 'report.json', '--enqueue-flow', flow)
    assert list(map(len, calls(tmp_path, 'screen'))) == [3,3,2]
    assert r['top_k'] == ['K=4','K=3','K=2']
    assert calls(tmp_path, 'score') == [['K=0', *r['top_k']]]
    assert r == json.loads((tmp_path / 'report.json').read_text())
    assert r['pruned_count'] == 3 and len(r['screened']) == 8
    assert r['best_spec'] == 'K=2' and r['elapsed_seconds'] > 0
    assert r['survivors'] == ['K=2','K=3']
    assert [json.loads(row)['spec'] for row in queue.read_text().splitlines()] == ['old','K=2','K=3']
    tbl = json.loads((tmp_path / 'table.json').read_text())
    assert {k: v for k, v in tbl.items() if k != 'rows'} == {
        'shape:4':dict(best_spec='K=2',value=5,base_value=20,speedup=4),
        'shape:8':dict(best_spec='K=3',value=4,base_value=12,speedup=3)}
    assert isinstance(tbl['rows'], list) and len(tbl['rows']) >= 4


def test_higher_and_base_fallback(tmp_path, fake):
    r = cli(tmp_path, '--param', 'K=0,2,3', '--direction', 'higher', '--screen', fake('screen'),
            '--score', fake('score'), '--emit-dispatch', 'table')
    assert r['best_spec'] == 'K=0'
    assert calls(tmp_path, 'score') == [['K=0','K=0','K=2','K=3']]
    assert all(x['speedup'] == 1 for k, x in json.loads((tmp_path/'table').read_text()).items() if k != 'rows')


def test_screen_only_dispatch_and_queue(tmp_path, fake):
    r = cli(tmp_path, '--param', 'K=0,2,3', '--direction', 'higher', '--screen', fake('mixed'),
            '--emit-dispatch', 'table', '--enqueue-flow', 'flow', '--top-k', 2)
    table = json.loads((tmp_path / 'table').read_text())
    assert table['shape:4']['best_spec'] == 'K=3'
    assert table['shape:4']['speedup'] == 4
    assert table['shape:8']['best_spec'] == 'K=0'
    rows = (tmp_path / 'flow/ready.queue.jsonl').read_text().splitlines()
    assert [json.loads(row)['spec'] for row in rows] == r['top_k'] == ['K=0', 'K=2']


def test_no_valid_screen(tmp_path, fake):
    r = cli(tmp_path, '--param', 'K=1,5,6', '--screen', fake('screen'), '--score', 'invalid')
    assert not r['top_k'] and r['best_spec'] is None and r['pruned_count'] == 3


@pytest.mark.parametrize('mode,msg', [('short','expected 2 JSON lines'), ('mismatch','case sets')])
def test_bad_protocol(tmp_path, fake, mode, msg):
    cli(tmp_path, '--param', 'K=0,2', '--screen', fake(mode), '--enqueue-flow', 'flow', error=msg)
    assert not (tmp_path / 'flow').exists()


def test_factory(tmp_path, fake):
    factory = tmp_path / 'factory'
    factory.write_text(f'#!{sys.executable}\nimport sys,json\nwith open("factory.log","a") as f: print(json.dumps(sys.argv[1:]),file=f)\n')
    factory.chmod(0o700)
    cli(tmp_path, '--param', 'K=0,2,3', '--screen', fake('screen'), '--factory-bin', factory,
        '--enqueue-flow', 'flow', '--top-k', 1)
    assert calls(tmp_path, 'factory') == [['enqueue','flow','--why','sweep (grid)','--','K=3']]
