"""Black-box CLI tests. No production database or ledgers required."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

KB = Path(__file__).resolve().parent.parent / 'kb.py'


@pytest.fixture
def run(tmp_path):
    def invoke(*args, code=0):
        proc = subprocess.run([sys.executable, str(KB), *args], cwd=tmp_path,
                              env=dict(os.environ, VJ_KB_DB=str(tmp_path / 'kb.sqlite')),
                              capture_output=True, text=True, timeout=10)
        assert proc.returncode == code, (proc.args, proc.stdout, proc.stderr)
        return json.loads(proc.stdout) if '--json' in args else proc.stdout
    return invoke


@pytest.fixture
def corpus(tmp_path, run):
    files = {
        'DEAD_ENDS.md': '# Avoid\n- Fuse MLA experts: slower on gfx906\n- Duplicate KV reads: bandwidth loss\n',
        'LEARNED.tsv': ('date\tlever\tresult\tmeasurement\n'
                        'today\tMoE MLA prefill\tKEEP\t64 experts 1M context +17%\n'
                        'today\tGDN draft\tDROP\twrong output\n'),
        'EXPLAINED.tsv': 'title\tcause\nGate failure\tStale object linked from cache\n',
        'TRIALS.md': '# Trials\n- Thermal cliff: MI50 throttled\n- Kept engram lookup: faster\n- Rejected draft width\n',
        'MEASURED_LESSONS.md': ('## Worked\n| Change | Result |\n|---|---|\n| BAR0 packet | +8% |\n'
                                '## Did not work\n| Idea | Why |\n|---|---|\n| Split reduction | overhead |\n'),
        'playbooks.json': json.dumps({'wins': [{'title': 'INT8 dense GEMV', 'expected_gain_note': '+8%',
                                                'regimes': ['single'], 'engine': 'nano'}]}),
        'SCORES.tsv': 'lane\tswitches\told30\tnew30\tsame bits\nmoe\trouter pack\t20\t21\tyes\n',
    }
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    sources = json.dumps({'ds41': [*files, 'missing.tsv']})
    output = run('harvest', '--sources', sources)
    assert 'ds41\tdead_end' in output and 'nano\twin' in output
    return sources


def test_harvest_idempotent_and_rebuild(run, corpus, tmp_path):
    def snapshot():
        with sqlite3.connect(tmp_path / 'kb.sqlite') as conn:
            conn.execute("INSERT INTO entries_fts(entries_fts,rank) VALUES('integrity-check',1)")
            return conn.execute('SELECT id,kind FROM entries ORDER BY id').fetchall()
    initial = snapshot()
    assert len(initial) == 12
    assert all(len(uid) == 40 for uid, _ in initial)
    assert {k for _, k in initial} == {'win', 'failure_cause', 'hardware_cliff', 'dead_end'}
    run('harvest', '--sources', corpus)
    assert snapshot() == initial
    (tmp_path / 'EXPLAINED.tsv').write_text('title\tcause\nGate failure\tCompiler mismatch\n')
    run('harvest', '--sources', corpus)
    assert snapshot() == initial
    assert not run('search', 'stale', '--json')
    assert run('search', 'mismatch', '--json')[0]['kind'] == 'failure_cause'


def test_manifest_and_db_precedence(run, tmp_path):
    (tmp_path / 'LEARNED.tsv').write_text('12-24\tplain\tDROP\tKV\tSlow KV gather\n')
    (tmp_path / 'sources.json').write_text(json.dumps([{'engine': 'hy41', 'path': 'LEARNED.tsv', 'regime': 'swarm'}]))
    run('--db', 'other/ledger.db', 'harvest', '--sources', 'sources.json')
    assert run('search', 'gather', '--json') == []
    row, = run('search', 'gather', '--db', 'other/ledger.db', '--json')
    assert (row['kind'], row['regime'], row['engine']) == ('dead_end', 'swarm', 'hy41')


def test_neutral_measurements_are_not_proven_wins(run, tmp_path):
    (tmp_path / 'LEARNED.tsv').write_text(
        '12-25\tcore\tRESULT\tgate\tFirst pass finished, all checks passed\n'
        '12-25\tcore\tKEEP\tgate\tFused gate 7% faster\n')
    run('harvest', '--sources', json.dumps({'hy41': ['LEARNED.tsv']}))
    win, = run('search', 'gate', '--kind', 'win', '--json')
    assert win['source_line'] == 2


def test_search_filters_and_punctuation(run, corpus):
    for query in ('* : ! () [] ? ^', '" OR NEAR(foobar,3) NOT x*', '𐍈 & ! \"', "'; DROP TABLE entries;--"):
        assert isinstance(run('search', query, '--json'), list)
    row, = run('search', '"MLA++/experts*"', '--engine', 'ds41', '--kind', 'dead_end', '--json')
    assert row['source_line'] == 2 and row['source_path'].endswith('DEAD_ENDS.md')
    assert {'mla', 'moe', 'gfx906'} <= set(row['arch_tags'].split())
    assert len(run('search', 'MLA', '--limit', '1', '--json')) == 1
    assert not run('search', 'MLA', '--engine', 'nano', '--json')
    play, = run('search', 'dense_gemv', '--json')
    assert play['impact'] == '+8%' and play['regime'] == 'single' and 'quant' in play['arch_tags']
    assert run('search', 'router pack', '--json')[0]['kind'] == 'win'
    assert run('search', 'Split reduction', '--json')[0]['kind'] == 'dead_end'


def test_check_advisory_strict_override(run, corpus):
    idea = ('check', 'Try fuse MLA experts!', '--engine', 'ds41')
    assert 'WARNING' in run(*idea)
    result = run(*idea, '--strict', '--json', code=6)
    assert result['blocked'] and result['dead_ends'][0]['high_confidence'] and result['wins']
    assert not run(*idea, '--strict', '--override-reason', 'different layout', '--json')['blocked']
    run(*idea, '--strict', '--override-reason', '  ', code=6)
    run('check', 'MLA', '--strict')
    run('check', 'Fuse MLA experts', '--engine', 'nano', '--strict')
    run('check', 'Never previously attempted', '--strict')


def test_brief_budget_and_bucket(run, corpus):
    for n in (1, 2, 3, 5):
        lines = run('brief', 'ds41', '--max-lines', str(n)).splitlines()
        assert len(lines) == n
    assert all(label in '\n'.join(lines) for label in ('[win]', '[dead_end]', '[hardware_cliff]'))
    rows = run('brief', 'ds41', '--bucket', 'MLA', '--max-lines', '2', '--json')
    assert len(rows) == 2 and all('mla' in row['arch_tags'].split() for row in rows)


def test_ingest_flow(run, tmp_path):
    rows = [{'event': 'start', 'round': 1, 'spec': {'block': 128}, 'why': 'pack GEMV'},
            {'event': 'done', 'round': 1, 'verdict': 'kept', 'gain': .15},
            {'round': 2, 'status': 'screened out', 'idea': 'slow gather'},
            {'round': 3, 'result': 'wrong', 'idea': 'skip check'},
            {'round': 4, 'verdict': 'failed', 'error': 'bad launch'},
            {'round': 5, 'verdict': 'rejected', 'idea': 'wide rows'},
            {'round': 6, 'verdict': 'interrupted'}]
    (tmp_path / 'log.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n{partial')
    (tmp_path / 'notes.md').write_text('# Notes\n- Kept BAR0 overlap: +8%\n')
    for _ in range(2):
        run('ingest-flow', str(tmp_path), '--engine', 'hy41')
    results = run('search', 'round', '--json')
    assert len(results) == 5
    assert sum(r['kind'] == 'dead_end' for r in results) == 3
    assert run('search', 'launch', '--json')[0]['kind'] == 'failure_cause'
    row, = run('search', 'pack GEMV', '--json')
    assert row['kind'] == 'win' and row['impact'] == '0.15' and row['source_line'] == 2
    assert run('search', 'overlap', '--json')[0]['engine'] == 'hy41'


def test_transfer_ranking(run, corpus):
    rows = run('transfer', '--arch', 'moe,mla,1m', '--experts', '64', '--ctx', '1048576', '--json')
    assert rows[0]['title'] == 'MoE MLA prefill'
    assert rows[0]['score'] > rows[-1]['score']
    assert {r['kind'] for r in rows} == {'win', 'dead_end'}
    assert all(r['engine'] == 'ds41' for r in rows)
    assert run('transfer', '--arch', 'quant', '--json')[0]['engine'] == 'nano'
