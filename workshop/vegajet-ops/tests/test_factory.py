import concurrent.futures
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import pytest

FACTORY = Path(__file__).resolve().parent.parent / 'factory.py'


@pytest.fixture
def flow(tmp_path):
    (tmp_path / 'check.py').write_text('''
import sys
assert len(sys.argv) == 2
if sys.argv[1] == 'bad':
    print('failed proof')
    sys.exit(4)
''')
    (tmp_path / 'screen.py').write_text('''
import sys, json
print('diagnostics')
for spec in sys.argv[1:]:
    if spec == 'invalid':
        print('no result')
        continue
    x = {'B': 10, 'fast': 7, 'slow': 15, 'tie': 10}.get(spec, 5)
    print(json.dumps({'cases': {'a': x, 'b': 10}, 'exact': spec != 'wrong'}))
print('finished')
''')
    (tmp_path / 'fake climb.py').write_text('''
import json, sys, time
from pathlib import Path
flow = Path(sys.argv[2])
with (flow / 'calls').open('a') as f:
    print(json.dumps(sys.argv[1:]), file=f)
while (flow / 'wait').exists():
    time.sleep(.01)
rc = flow / 'rc'
sys.exit(int(rc.read_text()) if rc.exists() else 0)
''')
    return tmp_path


def run(flow, command, *args, rc=0):
    cmd = [sys.executable, FACTORY, command, flow, *args]
    if command == 'drain':
        cmd.extend(['--climb-bin', flow / 'fake climb.py'])
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    assert result.returncode == rc, (result.stdout, result.stderr)
    return result.stdout + result.stderr


def enqueue(flow, spec, *args, rc=0):
    return run(flow, 'enqueue', spec, '--why', 'test ' + spec, *args, rc=rc)


def cmd(path):
    return shlex.join([sys.executable, str(path)])


def listing(flow):
    return json.loads(run(flow, 'list', '--json'))


def status(flow):
    return json.loads(run(flow, 'status', '--json'))


def records(flow, name='ready.queue.jsonl'):
    return [json.loads(line) for line in (flow / name).read_text().splitlines()]


def test_enqueue(flow):
    enqueue(flow, 'A B', '--engine', 'ds41', '--worker', 'w', '--check', cmd(flow / 'check.py'))
    item, = listing(flow)
    assert item['engine'] == 'ds41' and item['worker'] == 'w'
    assert item['priority'] == 0 and item['predicted_gain'] is None
    assert item['status'] == 'queued' and item['spec'] == 'A B'
    assert 'duplicate' in enqueue(flow, 'A B', rc=6)
    enqueue(flow, '   ', rc=6)
    assert 'failed proof' in enqueue(flow, 'bad', '--check', cmd(flow / 'check.py'), rc=6)
    assert listing(flow) == [item]
    enqueue(flow, 'A B', '--allow-dup')
    assert len(listing(flow)) == 2
    assert status(flow)['total_rejected'] == 3


def test_screen(flow):
    screen = ('--screen', cmd(flow / 'screen.py'))
    enqueue(flow, 'single', *screen)
    assert listing(flow)[0]['predicted_gain'] is None
    state = flow / '_state.json'
    state.write_text(json.dumps({'base': 'B'}))
    for spec in ['wrong', 'slow', 'tie', 'invalid']:
        enqueue(flow, spec, *screen, rc=6)
    enqueue(flow, 'fast', *screen)
    enqueue(flow, 'override', *screen, '--priority', '0')
    state.write_text(json.dumps({'best': {'spec': 'B'}, 'goal': {'direction': 'higher'}}))
    enqueue(flow, 'slow', *screen)
    items = listing(flow)
    assert [i['spec'] for i in items] == ['slow', 'fast', 'single', 'override']
    assert [i['priority'] for i in items] == [2.5, 1.5, 0, 0]
    assert items[-1]['predicted_gain'] == 2.5
    assert status(flow)['top'] == items[0]


def test_batch(flow):
    for spec, priority in [('last', '0'), ('first one', '3'), ('second', '2')]:
        enqueue(flow, spec, '--priority', priority)
    before = (flow / 'ready.queue.jsonl').read_bytes()
    run(flow, 'drain', '--min-batch', '4')
    preview = shlex.split(run(flow, 'drain', '--max-batch', '2', '--dry-run'))
    assert preview[:2] == ['python3', str(flow / 'fake climb.py')]
    assert preview[2:] == ['try', str(flow), '--why',
                           'factory batch (2): test first one; test second', '--',
                           'first one', 'second']
    assert not (flow / 'calls').exists() and not (flow / 'draining.json').exists()
    assert before == (flow / 'ready.queue.jsonl').read_bytes()
    run(flow, 'drain', '--max-batch', '2')
    assert records(flow, 'calls') == [preview[2:]]
    assert [i['spec'] for i in listing(flow)] == ['last']
    assert status(flow)['total_drained'] == 2
    assert not (flow / 'draining.json').exists()


@pytest.mark.parametrize('rc', [75, 4])
def test_return_code(flow, rc):
    enqueue(flow, 'later')
    enqueue(flow, 'now', '--priority', '2')
    enqueue(flow, 'now', '--priority', '2', '--allow-dup')
    before = listing(flow)
    (flow / 'rc').write_text(str(rc))
    run(flow, 'drain', '--max-batch', '2', rc=rc)
    assert records(flow) == (before if rc == 75 else before[2:])
    assert not (flow / 'draining.json').exists()
    event = records(flow, 'factory_history.jsonl')[-1]
    assert event['event'] == ('requeued_tempfail' if rc == 75 else 'drained')
    assert event['rc'] == rc and event['duration'] >= 0


@pytest.mark.parametrize('popped', [True, False])
def test_recovery(flow, popped):
    enqueue(flow, 'crashed')
    item, = listing(flow)
    item['status'] = 'draining'
    claim = flow / 'draining.json'
    claim.write_text(json.dumps({'pid': 99999999, 'items': [item]}))
    if popped:
        (flow / 'ready.queue.jsonl').write_text('')
    assert 'crashed' in run(flow, 'drain', '--dry-run')
    assert claim.exists()
    run(flow, 'drain')
    assert records(flow, 'calls')[0][-1:] == ['crashed']
    assert not claim.exists() and not listing(flow)


def test_completed_claim_is_not_replayed(flow):
    enqueue(flow, 'completed')
    item, = listing(flow)
    run(flow, 'drain')
    event = records(flow, 'factory_history.jsonl')[-1]
    claim = flow / 'draining.json'
    claim.write_text(json.dumps(dict(pid=99999999, batch=event['batch'], items=[item])))
    run(flow, 'drain')
    assert len(records(flow, 'calls')) == 1
    assert not listing(flow) and not claim.exists()


def test_prune(flow):
    for spec in ('old', 'done', 'scored', 'retry', 'fresh'):
        enqueue(flow, spec)
    items = records(flow)
    items[0]['created_at'] -= 73 * 3600
    (flow / 'ready.queue.jsonl').write_text(''.join(json.dumps(i) + '\n' for i in items))
    log = [dict(event='done', spec='done'), dict(event='start', round=1, spec='scored'),
           dict(event='done', round=1, verdict='rejected'),
           dict(event='done', spec='retry', verdict='not ready')]
    (flow / 'log.jsonl').write_text('\n'.join(map(json.dumps, log)))
    run(flow, 'prune')
    assert listing(flow) == items[3:]


def test_concurrent_producers_and_drain(flow):
    enqueue(flow, 'initial')
    wait = flow / 'wait'
    wait.touch()
    (flow / 'rc').write_text('75')
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        drain = pool.submit(run, flow, 'drain', rc=75)
        try:
            for _ in range(250):
                if (flow / 'calls').exists():
                    break
                time.sleep(.01)
            assert status(flow)['draining'] == 1
            enqueue(flow, 'initial', rc=6)
            list(pool.map(lambda i: enqueue(flow, str(i)), range(6)))
            assert 'already draining' in run(flow, 'drain')
        finally:
            wait.unlink()
        drain.result()
    assert len(records(flow, 'calls')) == 1
    assert records(flow)[0]['spec'] == 'initial'
    assert {i['spec'] for i in listing(flow)} == {'initial', *map(str, range(6))}


def test_timeout(flow):
    enqueue(flow, 'retry')
    (flow / 'wait').touch()
    run(flow, 'drain', '--timeout', '0.2', rc=124)
    assert listing(flow)[0]['spec'] == 'retry'
    assert not (flow / 'draining.json').exists()
