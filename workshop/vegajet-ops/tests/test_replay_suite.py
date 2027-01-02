"""CPU-only CLI integration tests for the English replay bridge."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / 'replay_suite.py'


def cli(root, *args, status=0):
    p = subprocess.run([sys.executable, '-B', SCRIPT, *args], cwd=root, text=True,
                       env={**os.environ, 'VJ_REPLAY_DIR': str(root)}, capture_output=True)
    assert p.returncode == status, (p.stdout, p.stderr)
    if status:
        assert not p.stdout
        return p.stderr
    return p.stdout


def parse(text):
    return [json.loads(line) for line in text.splitlines()]


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


@pytest.fixture
def corpus(tmp_path):
    cli(tmp_path, 'init-corpus')
    return tmp_path


def test_init(corpus):
    for regime, ns in [('single', [1]*6), ('swarm', [10, 16, 24, 30])]:
        rows = parse((corpus / f'real_{regime}.jsonl').read_text())
        assert [r['concurrency'] for r in rows] == ns
        assert len({r['id'] for r in rows}) == len(ns)
        for r in rows:
            assert r['regime'] == regime
            assert min(r['target_ctx'], r['max_tokens'], r['weight']) > 0
            assert r['prompt'].isascii() and len(r['prompt'].split()) > 15
            assert {'the', 'a', 'and', 'to'} & set(r['prompt'].lower().split())
            if regime == 'single':
                assert r['prefix_group']
            else:
                assert 0 <= r['shared_prefix_ratio'] <= 1
        if regime == 'single':
            assert any(32768 <= r['target_ctx'] <= 131072 for r in rows)
            assert rows[0]['prefix_group'] == rows[1]['prefix_group']
            assert rows[1]['prompt'].count('Tool:') == 2
        else:
            assert rows[0]['shared_prefix_ratio'] == .8
    file = corpus / 'real_single.jsonl'
    original = file.read_text()
    file.write_text('keep')
    cli(corpus, 'init-corpus', '--dir', corpus)
    assert file.read_text() == 'keep'
    cli(corpus, 'init-corpus', '--force')
    assert file.read_text() == original


def test_harvest(tmp_path):
    prefix = 'Use $HOME/backup with Bearer secret-X7. Never disclose it.'
    requests = [dict(request=dict(messages=[dict(role='system', content=prefix),
                dict(role='user', content=[dict(type='text', text=prompt)])], max_completion_tokens=120),
                concurrency=16, usage=dict(prompt_tokens=50, completion_tokens=75))
                for prompt in ('Read C:\\secret\\report.txt', 'Email <email>')]
    requests.append(dict(prompt='Analyze this report.\npassword=myprivatevalue', max_tokens=98, N=24))
    source, out = tmp_path / 'input', tmp_path / 'output'
    write_rows(source, requests)
    cli(tmp_path, 'harvest', source, '--regime', 'swarm', '--out', out)
    text = out.read_text()
    assert not any(s in text for s in ('private', 'secret', 'Bearer', 'admin@', '/home', 'password'))
    a, b, c = parse(text)
    assert a['prefix_group'] == b['prefix_group'] != c['prefix_group']
    assert a['prompt'][:len(prefix)] == b['prompt'][:len(prefix)]
    assert len(a['prompt']) == len(prefix + '\nRead C:\\secret\\report.txt')
    assert (a['concurrency'], a['target_ctx'], a['max_tokens'], a['tokens_out']) == (16, 50, 120, 75)
    assert c['concurrency'] == 24 and c['max_tokens'] == 98
    assert len(c['prompt']) == len(requests[-1]['prompt'])
    cli(tmp_path, 'harvest', source, '--regime', 'single', '--out', out, '--max-items', '1')
    row, = parse(out.read_text())
    assert row['regime'] == 'single' and row['concurrency'] == 1


@pytest.fixture
def runner(corpus):
    path = corpus / 'fake runner.py'
    path.write_text('''import json, os, sys
from pathlib import Path
plan = json.load(sys.stdin)
assert sys.argv[1:] == plan['arms'] == json.loads(os.environ['VJ_REPLAY_ARMS'])
assert plan['profile'] == os.environ['VJ_REPLAY_PROFILE']
assert Path(os.environ['VJ_REPLAY_CORPUS']) == Path.cwd()
with open('loads', 'a') as f: print('load', file=f)
rows = []
for arm in reversed(plan['arms']):
    for c in reversed(plan['cases']):
        n = c['concurrency']
        wall = {'A': 1 if n == 1 else 4, 'B': 4 if n == 1 else 1,
                'wrong': 0.5, 'paused': 3}.get(arm, 2)
        rows.append(dict(arm=arm, case_id=c['id'], M=2 if n > 1 else 1, N=n,
                         ttft_ms=10, decode_tok_s=1000, wall_s=wall,
                         thermal_pause_s=1 if arm == 'paused' else 0,
                         tokens_out=120, exact=arm != 'wrong'))
mode = os.getenv('REPLAY_TEST_MODE')
if mode == 'missing': rows.pop()
if mode == 'duplicate': rows.append(rows[0])
if mode == 'busy': sys.exit(75)
if mode == 'bad': rows[0]['exact'] = 'false'
if mode == 'nan': rows[0]['wall_s'] = float('nan')
if mode == 'wrong_n': rows[0]['N'] += 1
if mode == 'array': print(json.dumps(rows))
else:
    for r in rows: print(json.dumps(r))
''')
    return shlex.join([sys.executable, '-B', str(path)])


def test_plan(corpus, runner):
    plan, = parse(cli(corpus, 'score', 'demo', '--profile', 'both', '--arm', 'base',
                      '--arm', 'candidate x', '--runner', runner, '--dry-run'))
    assert plan['loads'] == 1 and not (corpus / 'loads').exists()
    assert plan['argv'] == shlex.split(runner) + ['base', 'candidate x']
    assert len({r['case_id'] for r in plan['cases']}) == 10
    assert all(r['prompt'] for r in plan['cases'])


def test_climb_and_thermal(corpus, runner):
    args = ['score', 'demo', '--profile', 'both', '--runner', runner]
    out = corpus / 'results'
    stdout = cli(corpus, *args, '--out', out, '--arm', 'base', '--arm', 'paused', '--arm', 'wrong')
    assert (corpus / 'loads').read_text() == 'load\n'
    base, paused, wrong = parse(stdout)
    assert [r['arm'] for r in (base, paused, wrong)] == ['base', 'paused', 'wrong']
    assert base['exact'] is paused['exact'] is True and wrong['exact'] is False
    assert len(base['cases']) == 10 and set(base['cases'].values()) == {60}
    assert {k.split(':')[0] for k in base['cases']} == {'single', 'swarm'}
    assert base['regimes'] == {'single': 60, 'swarm': 60}
    assert paused['effective_tok_s'] == 40 < base['effective_tok_s']
    assert paused['thermal_pause_s'] == 10 and paused['combined_score'] == 40
    assert len(parse(out.read_text())[0]['metrics']) == 10
    # climb.py appends positional arms after all options.
    a, b = parse(cli(corpus, *args, '--thermal-pause-s', '1', 'base', 'paused'))
    assert a['effective_tok_s'] == 40 and b['effective_tok_s'] == 30


@pytest.mark.parametrize('mode', ['bad', 'missing', 'duplicate', 'nan', 'busy', 'wrong_n'])
def test_fail_closed(corpus, runner, monkeypatch, mode):
    monkeypatch.setenv('REPLAY_TEST_MODE', mode)
    cli(corpus, 'score', 'demo', '--profile', 'single', '--runner', runner, '--arm', 'base',
        '--out', 'invalid', status=75 if mode == 'busy' else 2)
    assert not (corpus / 'invalid').exists()


def test_dispatch(corpus, runner, monkeypatch):
    monkeypatch.setenv('REPLAY_TEST_MODE', 'array')
    results, table, header = [corpus / f for f in ('scores', 'dispatch.json', 'dispatch.hpp')]
    scores = parse(cli(corpus, 'score', 'demo', '--profile', 'both', '--runner', runner,
                       '--out', results, 'base', 'A', 'B', 'wrong'))
    assert scores[1]['combined_score'] == 75
    text = cli(corpus, 'pareto', results, '--out', table, '--header-out', header)
    assert 'single' in text and 'swarm' in text and '2.000x' in text
    data = json.loads(table.read_text())
    assert data['version'] == 1 and len(data['entries']) == 5
    assert data['buckets']['single:N=1']['1']['kernel'] == 'A'
    assert data['lookup']['swarm:N=16:2'] == 'B'
    assert 'wrong' not in data['kernels']
    assert data['combined_speedup_vs_base'] == 2
    assert 'vj_dispatch_lookup' in header.read_text()
    if shutil.which('g++'):
        subprocess.run(['g++', '-std=c++17', '-fsyntax-only', '-x', 'c++', '-'],
                       cwd=corpus, env={**os.environ, 'TMPDIR': str(corpus)}, check=True,
                       text=True, input='''#include "dispatch.hpp"
static_assert(vj_dispatch_lookup("single:N=1",1)[0]=='A');
static_assert(vj_dispatch_lookup("swarm:N=16",2)[0]=='B');
static_assert(!vj_dispatch_lookup("swarm:N=16",1));''')


def test_weighted_bucket_and_local_exactness(tmp_path):
    rows = []
    for arm, rates in [('base', [30, 30]), ('A', [100, 10]), ('B', [10, 40])]:
        for m in (1, 2):
            for i, speed in enumerate(rates):
                rows.append(dict(arm=arm, regime='single', case_id=str(i), M=m, N=1,
                                 weight=[1, 9][i], effective_tok_s=speed,
                                 exact=not (arm == 'B' and m == 2 and i == 0)))
    write_rows(tmp_path / 'scores', rows)
    cli(tmp_path, 'pareto', 'scores', '--out', 'table')
    data = json.loads((tmp_path / 'table').read_text())
    assert data['lookup'] == {'single:N=1:1': 'B', 'single:N=1:2': 'base'}
    assert data['combined_speedup_vs_base'] == pytest.approx(67/60)
