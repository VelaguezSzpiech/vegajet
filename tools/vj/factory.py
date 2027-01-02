#!/usr/bin/env python3
"""Concurrent CPU producers, one at-least-once climb batch per flow."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid

CLIMB = __import__('os').path.expandvars('$HOME/.agents/skills/hillclimb/scripts/climb.py')
QUEUE = 'ready.queue.jsonl'
CLAIM = 'draining.json'
HISTORY = 'factory_history.jsonl'


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':'))


def sync_dir(flow):
    fd = os.open(flow, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def replace(path, records):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            for record in records:
                out.write(encode(record) + '\n')
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(tmp, path)
            sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


def rows(path):
    if path.exists():
        with path.open() as src:
            for line in src:
                if line.strip():
                    if path.name != QUEUE:
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            continue
                    else:
                        yield json.loads(line)


def audit(flow, event, **fields):
    data = encode(dict(ts=time.time(), event=event, **fields)).encode() + b'\n'
    with (flow / HISTORY).open('a+b') as out:
        # Discard an interrupted final append before recording another event.
        end = out.tell()
        while end:
            out.seek(end - 1)
            if out.read(1) == b'\n':
                break
            end -= 1
        out.truncate(end)
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    sync_dir(flow)


def alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        raise ValueError('invalid claim pid')
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def restore(queue, items):
    # Claim is durable BEFORE pop. A crash can leave both copies; remove only
    # the overlapping occurrences, never all entries sharing a spec/hash.
    front = [dict(item, status='queued') for item in items]
    overlap = Counter(map(encode, front))
    for item in queue:
        key = encode(item)
        if overlap[key]:
            overlap[key] -= 1
        else:
            front.append(item)
    return front


def clear_claim(flow):
    (flow / CLAIM).unlink()
    sync_dir(flow)


@contextmanager
def locked(flow, mutate=False):
    flow.mkdir(parents=True, exist_ok=True)
    with (flow / 'factory.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        queue = list(rows(flow / QUEUE))
        path = flow / CLAIM
        active = []
        if path.exists():
            claim = json.loads(path.read_text())
            batch = claim.get('batch')
            if alive(claim['pid']):
                active = claim['items']
            else:
                # A completed batch can survive a crash just before unlink.
                committed = batch and any(r.get('batch') == batch and r['event'] == 'drained'
                                          for r in rows(flow / HISTORY))
                if not committed:
                    queue = restore(queue, claim['items'])
                    if mutate:
                        replace(flow / QUEUE, queue)
                        audit(flow, 'requeued_crash', batch=batch, count=len(claim['items']))
                if mutate:
                    clear_claim(flow)
        yield queue, active


def execute(argv, timeout, offline=False):
    options = {}
    if offline:
        options.update(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       errors='replace', env=dict(os.environ, HIP_VISIBLE_DEVICES='',
                       ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES=''))
    with subprocess.Popen(argv, start_new_session=True, **options) as proc:
        try:
            output, _ = proc.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.communicate(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            raise
        return proc.returncode, output


def offline(cmd, specs):
    args = shlex.split(cmd)
    if not args:
        raise ValueError('empty command')
    rc, output = execute(args + specs, 120, offline=True)
    if rc:
        raise ValueError(f'rc={rc}: {output.strip()[-160:]}')
    return output


def screen(flow, cmd, spec):
    path = flow / '_state.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    base = state.get('base', state.get('best', {}).get('spec'))
    direction = state.get('direction', state.get('goal', {}).get('direction', 'lower'))
    if direction not in ('lower', 'higher'):
        raise ValueError('invalid direction')
    results = []
    for line in offline(cmd, [base, spec] if base is not None else [spec]).splitlines():
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict) and 'cases' in result:
            results.append(result)
    results = results[-2:]
    if not results or (base is not None and len(results) != 2):
        raise ValueError('missing screen results')
    means = []
    for result in results:
        cases = result['cases']
        if result.get('exact') is not True:
            raise ValueError('not exact')
        if not isinstance(cases, dict) or not cases or cases.keys() != results[0]['cases'].keys():
            raise ValueError('invalid or mismatched cases')
        values = list(map(float, cases.values()))
        if not all(map(math.isfinite, values)):
            raise ValueError('nonfinite result')
        means.append(statistics.fmean(values))
    if len(means) == 1:  # No baseline: exactness only, no invented gain.
        return None
    gain = (means[1] - means[0]) * (1 if direction == 'higher' else -1)
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError(f'gain={gain:g}')
    return gain


def enqueue(a):
    gain = None
    stage = 'spec'
    reason = None
    try:
        if not a.spec.strip():
            raise ValueError('empty')
        if a.check is not None:
            stage = 'check'
            offline(a.check, [a.spec])
        if a.screen is not None:
            stage = 'screen'
            gain = screen(a.flow, a.screen, a.spec)
    except (ValueError, TypeError, OSError, ArithmeticError, subprocess.TimeoutExpired) as exc:
        reason = f'{stage}: {exc}'[:240]
    with locked(a.flow, mutate=True) as (queue, active):
        if not reason and not a.allow_dup and any(i['spec'] == a.spec for i in queue + active):
            reason = 'duplicate'
        if reason:
            audit(a.flow, 'rejected', spec=a.spec, worker=a.worker, reason=reason)
            print('rejected:', reason, file=sys.stderr)
            return 6
        item = dict(id=hashlib.sha1(a.spec.encode()).hexdigest()[:12], spec=a.spec,
                    priority=a.priority if a.priority is not None else gain or 0.0,
                    predicted_gain=gain, engine=a.engine, why=a.why, worker=a.worker,
                    created_at=time.time(), status='queued')
        queue.append(item)
        replace(a.flow / QUEUE, queue)
        audit(a.flow, 'enqueued', **item)
    print(f"queued {item['id']} priority={item['priority']:g} {a.spec}")


def rank(item):
    return -item['priority'], item['created_at']


def drain(a):
    flow = a.flow
    with locked(flow, mutate=not a.dry_run) as (queue, active):
        if active:
            print(f'already draining {len(active)}')
            return 0
        if len(queue) < a.min_batch:
            print(f'queued {len(queue)} < minimum {a.min_batch}')
            return 0
        queue.sort(key=rank)
        items = queue[:a.max_batch]
        specs = [i['spec'] for i in items]
        why = f'factory batch ({len(items)}): ' + '; '.join(i['why'] for i in items)
        cmd = ['python3', a.climb_bin, 'try', str(flow), '--why', why, '--', *specs]
        if a.dry_run:
            print(shlex.join(cmd))
            return 0
        batch = uuid.uuid4().hex
        for item in items:
            item['status'] = 'draining'
        log_size_before = (flow / 'log.jsonl').stat().st_size if (flow / 'log.jsonl').exists() else 0
        replace(flow / CLAIM, [dict(pid=os.getpid(), batch=batch, items=items)])
        replace(flow / QUEUE, queue[len(items):])
        audit(flow, 'draining', batch=batch, specs=specs)

    start = time.monotonic()
    event = 'drained'
    try:
        rc, _ = execute(cmd, a.timeout)
        if rc == 75:
            event = 'requeued_tempfail'
        elif rc != 0:
            log_path = flow / 'log.jsonl'
            log_size_after = log_path.stat().st_size if log_path.exists() else 0
            if log_size_after == log_size_before and rc in (1, 2):
                event = 'requeued_refused'
    except subprocess.TimeoutExpired:
        rc, event = 124, 'requeued_timeout'
    except OSError as exc:
        print(exc, file=sys.stderr)
        rc, event = 1, 'requeued_launch_error'
    duration = time.monotonic() - start
    with locked(flow, mutate=True) as (queue, _):
        if json.loads((flow / CLAIM).read_text())['batch'] != batch:
            raise ValueError('claim changed during drain')
        if event != 'drained':
            replace(flow / QUEUE, restore(queue, items))
        audit(flow, event, batch=batch, specs=specs, count=len(items), rc=rc, duration=duration)
        clear_claim(flow)
    print(f'{event} {len(items)} rc={rc} duration={duration:.2f}s')
    return rc if rc >= 0 else 128 - rc


def prune(a):
    with locked(a.flow, mutate=True) as (queue, _):
        state_path = a.flow / '_state.json'
        current_base = None
        if state_path.exists():
            try:
                st = json.loads(state_path.read_text())
                current_base = st.get('best', {}).get('spec')
            except (ValueError, AttributeError):
                current_base = None
        starts, done = {}, set()
        for row in rows(a.flow / 'log.jsonl'):
            if row.get('event') == 'start':
                starts[row['round']] = (row.get('spec'), row.get('base'))
            elif row.get('event') == 'done' and row.get('verdict') not in ('not ready', 'interrupted', 'failed'):
                start_spec, start_base = starts.get(row.get('round'), (None, None))
                spec = row.get('spec', start_spec)
                if spec is not None and (current_base is None or start_base in (None, current_base)):
                    done.add(spec)
        cutoff = time.time() - a.max_age_hours * 3600
        keep = [i for i in queue if i['created_at'] >= cutoff and i['spec'] not in done]
        removed = len(queue) - len(keep)
        if removed:
            replace(a.flow / QUEUE, keep)
            audit(a.flow, 'pruned', count=removed)
    print(f'pruned {removed}')


def show(a):
    with locked(a.flow) as (queue, active):
        queue.sort(key=rank)
        if a.command == 'list':
            if a.json:
                print(encode(queue))
            else:
                for i in queue:
                    print(f"{i['id']} {i['priority']:g} {i['spec']} — {i['why']}")
            return
        counts = Counter()
        for row in rows(a.flow / HISTORY):
            counts[row['event']] += row.get('count', 1)
        summary = dict(queued=len(queue), draining=len(active), top=queue[0] if queue else None,
                       total_drained=counts['drained'], total_rejected=counts['rejected'])
    if a.json:
        print(encode(summary))
    else:
        summary['top'] = queue[0]['spec'] if queue else '-'
        print(' '.join(f'{k}={v}' for k, v in summary.items()))


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError('must be finite')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    def command(name, func):
        p = commands.add_parser(name)
        p.add_argument('flow', type=Path)
        p.set_defaults(func=func)
        return p

    p = command('enqueue', enqueue)
    p.add_argument('spec')
    p.add_argument('--why', required=True)
    for flag in ('engine', 'check', 'screen'):
        p.add_argument('--' + flag)
    p.add_argument('--priority', type=finite)
    p.add_argument('--worker', default=os.getenv('USER') or socket.gethostname())
    p.add_argument('--allow-dup', action='store_true')
    for name in ('list', 'status'):
        command(name, show).add_argument('--json', action='store_true')
    p = command('drain', drain)
    p.add_argument('--max-batch', type=int, default=6)
    p.add_argument('--min-batch', type=int, default=1)
    p.add_argument('--timeout', type=finite, default=3600)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--climb-bin', default=CLIMB)
    command('prune', prune).add_argument('--max-age-hours', type=finite, default=72)
    a = parser.parse_args()
    if a.command == 'drain' and (not 1 <= a.min_batch <= a.max_batch or a.timeout <= 0):
        parser.error('require 1 <= min-batch <= max-batch and positive timeout')
    if a.command == 'prune' and a.max_age_hours < 0:
        parser.error('negative max age')
    try:
        return a.func(a)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'factory: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
