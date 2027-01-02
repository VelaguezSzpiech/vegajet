#!/usr/bin/env python3
"""Crash-safe hillclimb ledger. Flow directory layout follows /claude-api hillclimb.

  climb.py init FLOW --score CMD --base SPEC [--check CMD] [--screen CMD] [--direction lower|higher]
                     [--reps 3] [--min-gain X] [--timeout SEC]
  climb.py try FLOW SPEC [SPEC ...] --why TEXT [--fixed TEXT]
                     check and screen each SPEC, then one batch: best and all candidates, keep or reject
  climb.py status FLOW                     best, recent rounds, what to do next
  climb.py note FLOW TEXT                  a lesson every later worker sees
  climb.py approve FLOW                    the owner accepts a changed score, check or screen program

SCORE is run as: CMD SPEC [SPEC ...], all specs in ONE process (one model load), in the order given.
It prints one JSON line per spec, as the last lines, same order:
  {"cases": {"<id>": number, ...}, "exact": true|false}
CHECK CMD SPEC (CPU only, exit 0 = may run) and SCREEN CMD SPEC... (simulator, same output as SCORE) are optional.
Exit 75 means the machine was not ready (queue closed, card held): nothing is counted against a spec.
"""
import argparse, fcntl, hashlib, json, math, os, re, shlex, signal, statistics, subprocess, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
import maintain

PLATEAU = 8          # rejected tries in a row before the structure has to change
REPEAT = 2           # identical failures in a row before --fixed is required
TEMPFAIL = 75


def die(msg):
    print('CLIMB REFUSED: ' + msg)
    sys.exit(1)


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'ab+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if f.tell():                       # a torn last line must not swallow this row
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b'\n':
                f.write(b'\n')
        f.write((json.dumps(obj) + '\n').encode())
        f.flush()
        os.fsync(f.fileno())


def rows(path):
    good = []
    if path.exists():
        for line in path.read_text(errors='replace').splitlines():
            try:
                good.append(json.loads(line))
            except ValueError:             # torn line: keep a copy, carry on
                bad = path.with_suffix('.bad')
                if not bad.exists() or line not in bad.read_text(errors='replace'):
                    with open(bad, 'a') as f:
                        f.write(line + '\n')
    return good


_ACTIVE_PROC = None


def _handle_sigterm(signum, frame):
    global _ACTIVE_PROC
    if _ACTIVE_PROC is not None and _ACTIVE_PROC.poll() is None:
        try:
            os.killpg(_ACTIVE_PROC.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    sys.exit(128 + signum)


signal.signal(signal.SIGTERM, _handle_sigterm)


def run(cmd, specs, timeout):
    """(list of result dicts or None, failure text or None, seconds, tempfail)"""
    global _ACTIVE_PROC
    start = time.time()
    p = subprocess.Popen(shlex.split(cmd) + specs, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors='replace', start_new_session=True)
    _ACTIVE_PROC = p
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
        return None, f'timeout after {timeout} s', time.time() - start, False
    finally:
        _ACTIVE_PROC = None
    sec = time.time() - start
    lines = [l for l in out.splitlines() if l.strip()]
    if p.returncode == TEMPFAIL:
        return None, lines[-1] if lines else 'not ready', sec, True
    if p.returncode:
        return None, f'rc={p.returncode}: ' + (lines[-1] if lines else 'no output'), sec, False
    try:
        res = [json.loads(l) for l in lines[-len(specs):]]
        assert len(res) == len(specs)
        for r in res:
            assert r['cases'] and all(math.isfinite(float(v)) for v in r['cases'].values())
            assert set(r['cases']) == set(res[0]['cases'])
    except Exception:
        return None, 'bad result lines: ' + (lines[-1][:200] if lines else 'no output'), sec, False
    return res, None, sec, False


def harness_hash(cmds):
    h = hashlib.sha256()
    for cmd in filter(None, cmds):
        h.update(cmd.encode())
        for part in shlex.split(cmd):
            if os.path.isfile(part):
                h.update(Path(part).read_bytes())
    return h.hexdigest()


def signature(text):
    return hashlib.sha1(re.sub(r'0x[0-9a-f]+|\d+', 'N', text.lower()).encode()).hexdigest()[:12]


def failures_in_a_row(log):
    n, sig = 0, None
    for r in reversed([x for x in log if x['event'] == 'done']):
        if r['verdict'] not in ('failed', 'wrong') or (sig and r['signature'] != sig):
            break
        sig, n = r['signature'], n + 1
    return n, sig


def close_interrupted(flow):
    log = rows(flow / 'log.jsonl')
    started = {r['round'] for r in log if r['event'] == 'start'}
    for n in sorted(started - {r['round'] for r in log if r['event'] == 'done'}):
        append(flow / 'log.jsonl', {'event': 'done', 'round': n, 'verdict': 'interrupted', 'ts': time.time()})


def init(a):
    flow = Path(a.flow)
    if (flow / '_state.json').exists():
        die(f'{flow} already has a state; use status')
    (flow / 'baseline').mkdir(parents=True, exist_ok=True)
    diffs, values = [], []
    for rep in range(a.reps):                       # base against itself: the noise a real gain must beat
        res, err, sec, temp = run(a.score, [a.base, a.base], a.timeout)
        if err:
            if temp:
                print(f'CLIMB NOT READY: baseline run {rep + 1}: {err}')
                sys.exit(TEMPFAIL)
            die(f'baseline run {rep + 1}: {err}')
        if not all(r.get('exact', True) for r in res):
            die('the baseline is not exact; fix the score command or the base first')
        for k, v in res[0]['cases'].items():
            append(flow / 'baseline/results.jsonl', {'prompt_id': k, 'rep': rep, 'grade': {'value': v}, 'latency_s': sec})
        means = [statistics.fmean(r['cases'].values()) for r in res]
        values += means
        diffs.append(means[1] - means[0])
    noise = math.sqrt(statistics.fmean(d * d for d in diffs))
    floor = max(a.min_gain, 2 * noise / math.sqrt(a.reps))
    ids = sorted(res[0]['cases'])
    save(flow / '_state.json', {
        'current_round': 0, 'reps': a.reps, 'train_ids': ids, 'test_ids': [],
        'goal': {'target': 'value', 'direction': a.direction, 'hold': ['exact']},
        'metrics': [{'id': 'value', 'kind': 'float', 'better': a.direction}],
        'best': {'round': 0, 'test_score': statistics.fmean(values), 'spec': a.base},
        'score': a.score, 'check': a.check, 'screen': a.screen, 'timeout': a.timeout,
        'harness_sha': harness_hash([a.score, a.check, a.screen]), 'min_gain': floor, 'noise': noise})
    print(f'baseline {statistics.fmean(values):.6g}, same-build noise {noise:.3g}, smallest gain that counts {floor:.3g}')


def measure(st, specs, base, reps):
    """Paired gains per candidate and case, best and candidates in one batch, order reversed every other rep."""
    sign = -1 if st['goal']['direction'] == 'lower' else 1
    batch = [base] + specs
    gains = {c: {} for c in specs}
    values = {c: {} for c in specs}
    exact = {c: True for c in specs}
    seconds = 0.0
    for rep in range(reps):
        order = batch if rep % 2 == 0 else batch[::-1]
        res, err, sec, temp = run(st['score'], order, st['timeout'])
        seconds += sec
        if err:
            return None, err, seconds, temp
        got = dict(zip(order, res))
        for c in specs:
            exact[c] = exact[c] and got[c].get('exact', True)
            if set(got[c]['cases']) != set(got[base]['cases']):
                return None, f'cases of {c} differ from the base', seconds, False
            for k, v in got[c]['cases'].items():
                gains[c].setdefault(k, []).append(sign * (v - got[base]['cases'][k]))
                values[c].setdefault(k, []).append(v)
    return (gains, values, exact), None, seconds, False


def judge(st, gains, exact):
    if not exact:
        return 'wrong', 0.0, 0.0
    reps = len(next(iter(gains.values())))
    per_rep = [statistics.fmean(d[i] for d in gains.values()) for i in range(reps)]
    gain = statistics.fmean(per_rep)
    err = statistics.stdev(per_rep) / math.sqrt(reps) if reps > 1 else 0.0
    worst = min(statistics.fmean(d) for d in gains.values())
    keep = gain > st['min_gain'] and gain - 2 * err > 0 and worst > -st['min_gain'] - 2 * st['noise']
    return ('pass' if keep else 'rejected'), gain, err


def attempt(a, flow, st):
    if harness_hash([st['score'], st.get('check'), st.get('screen')]) != st['harness_sha']:
        die('the score, check or screen program changed. The owner runs: climb.py approve ' + str(flow))
    log = rows(flow / 'log.jsonl')
    n_fail, _ = failures_in_a_row(log)
    if n_fail >= REPEAT and not a.fixed:
        die(f'the last {n_fail} runs failed the same way. Reproduce it off the cards, fix it, then pass --fixed "cause and change".')
    base = st['best']['spec']
    done_rounds = {r['round']: r['verdict'] for r in log if r['event'] == 'done'}
    scored = {r['spec'] for r in log if r['event'] == 'start' and r['base'] == base
              and done_rounds.get(r['round']) in ('kept', 'passed', 'rejected', 'screened out', 'wrong')}
    specs = [s for s in dict.fromkeys(a.spec) if s not in scored and s != base]
    if not specs:
        die('every spec here was already scored against the current best')
    first = max([r['round'] for r in log], default=0) + 1
    rounds = {s: first + i for i, s in enumerate(specs)}
    for s, n in rounds.items():
        append(flow / 'log.jsonl', {'event': 'start', 'round': n, 'spec': s, 'base': base, 'why': a.why, 'fixed': a.fixed, 'ts': time.time()})
        (flow / f'v{n}').mkdir(exist_ok=True)
        (flow / f'v{n}/change.md').write_text(f'{a.why}\n\nbase: {base}\ncandidate: {s}\n')

    def done(spec, verdict, **extra):
        n = rounds[spec]
        append(flow / 'log.jsonl', {'event': 'done', 'round': n, 'verdict': verdict, 'ts': time.time(), **extra})
        save(flow / f'v{n}/summary.json', {'description': a.why, 'target': 'code'})
        if verdict in ('kept', 'wrong', 'failed'):
            maintain.emit(f'round {n} {verdict}: {spec!r} ({a.why}) {json.dumps(extra)[:600]}; ledger {flow}/log.jsonl', flow.parent.resolve(), urgent=verdict != 'kept')
        print(f'round {n} [{spec}]: {verdict}' + ''.join(f', {k}={v}' for k, v in extra.items() if k != 'signature'))

    def fail(spec, err, verdict='failed', **extra):
        done(spec, verdict, error=err[:300], signature=signature(err), **extra)

    live = []
    had_tempfail = False
    for s in specs:                                  # CPU check first: no card time for what cannot run
        if st.get('check'):
            p = subprocess.run(shlex.split(st['check']) + [s], capture_output=True, text=True, errors='replace', timeout=st['timeout'])
            if p.returncode:
                lines = (p.stdout + p.stderr).strip().splitlines()
                if p.returncode == TEMPFAIL:
                    had_tempfail = True
                    done(s, 'not ready', error=(lines or ['?'])[-1])
                else:
                    fail(s, 'check: ' + (lines or ['failed'])[-1])
                continue
        live.append(s)
    if live and st.get('screen'):
        res, err, _, temp = run(st['screen'], [base] + live, st['timeout'])
        if err:
            for s in live:
                done(s, 'not ready', error=err) if temp else fail(s, 'screen: ' + err)
            if temp:
                sys.exit(TEMPFAIL)
            return
        sign = -1 if st['goal']['direction'] == 'lower' else 1
        old = statistics.fmean(res[0]['cases'].values())
        for s, r in zip(list(live), res[1:]):
            gain = sign * (statistics.fmean(r['cases'].values()) - old)
            if not r.get('exact', True) or gain <= 0:
                live.remove(s)
                done(s, 'screened out', gain=round(gain, 6), exact=r.get('exact', True))
    if not live:
        if had_tempfail:
            sys.exit(TEMPFAIL)
        return

    got, err, seconds, temp = measure(st, live, base, st['reps'])
    if err:
        for s in live:                               # which spec broke a shared batch is unknown
            done(s, 'not ready', error=err) if temp else fail(s, err, seconds=round(seconds))
        if len(live) > 1 and not temp:
            print('one spec may have broken the batch: try them one at a time')
        if temp:
            sys.exit(TEMPFAIL)
        return
    gains, values, exact = got
    verdicts = {s: judge(st, gains[s], exact[s]) for s in live}
    passed = sorted((s for s in live if verdicts[s][0] == 'pass'), key=lambda s: -verdicts[s][1])
    winner = None
    if passed:                                       # the winner is measured once more before it becomes the best
        c = passed[0]
        again, err, sec, ctemp = measure(st, [c], base, st['reps'])
        seconds += sec
        if ctemp:
            for s in live:
                done(s, 'not ready', error=err or 'confirm run tempfail')
            sys.exit(TEMPFAIL)
        if again and judge(st, again[0][c], again[2][c])[0] == 'pass':
            winner = c
        else:
            verdicts[c] = ('rejected', verdicts[c][1], verdicts[c][2])
            print(f'[{c}] did not hold up in the confirming run' + (f': {err}' if err else ''))
    for s in live:
        verdict, gain, stderr = verdicts[s]
        n = rounds[s]
        for k, vals in values[s].items():
            for rep, v in enumerate(vals):
                append(flow / f'v{n}/results.jsonl', {'prompt_id': k, 'rep': rep, 'grade': {'value': v}, 'latency_s': seconds})
        extra = {'gain': round(gain, 6), 'stderr': round(stderr, 6), 'seconds': round(seconds)}
        if verdict == 'wrong':
            fail(s, 'wrong result: candidate is not exact', 'wrong', seconds=round(seconds))
        elif s == winner:
            st['best'] = {'round': n, 'test_score': statistics.fmean(statistics.fmean(v) for v in values[s].values()), 'spec': s}
            done(s, 'kept', **extra)
        else:
            done(s, 'passed' if verdict == 'pass' else 'rejected', **extra)
    st['current_round'] = max(rounds.values())
    save(flow / '_state.json', st)
    others = [s for s in passed if s != winner and verdicts[s][0] == 'pass']
    if winner and others:
        print('also faster than the old best: ' + ', '.join(others) + '. Gains do not simply add: try each combined with the new best.')


def status(flow, st):
    log = rows(flow / 'log.jsonl')
    start = {r['round']: r for r in log if r['event'] == 'start'}
    done = [r for r in log if r['event'] == 'done']
    b = st['best']
    print(f"best: {b['spec']}  value {b['test_score']:.6g} ({st['goal']['direction']} is better, round {b['round']})")
    for r in done[-8:]:
        s = start.get(r['round'], {})
        print(f"  {r['round']:3d} {r['verdict']:12s} {r.get('gain', '')!s:>10} {s.get('why', '')[:90]} {r.get('error', '')[:120]}")
    for name in ('KNOWN.md', 'PROPOSALS.md'):
        extra = flow.resolve().parent / name
        if extra.exists():
            print(f'  {name} (unreviewed): {extra}')
    for note in (flow / 'notes.md').read_text().splitlines()[-10:] if (flow / 'notes.md').exists() else []:
        print('  note: ' + note)
    nt_file = flow / 'next_target.json'
    if nt_file.is_file():
        try:
            nt = json.loads(nt_file.read_text(errors='replace'))
            if isinstance(nt, dict) and nt.get('recommendation'):
                print(f"  mri-next: {nt['recommendation']}")
        except ValueError:
            pass
    q_file = flow / 'ready.queue.jsonl'
    if q_file.is_file():
        q_items = [r for r in rows(q_file) if isinstance(r, dict) and r.get('status', 'queued') == 'queued']
        if q_items:
            def _prio(r):
                try:
                    return float(r.get('priority', 0.0))
                except (TypeError, ValueError):
                    return 0.0
            top = max(q_items, key=_prio)
            print(f"  factory: {len(q_items)} candidate(s) queued (top: {top.get('spec', '?')}) -> vj factory drain {flow}")
    since = 0
    for r in reversed(done):
        if r['verdict'] == 'kept':
            break
        since += r['verdict'] in ('rejected', 'screened out', 'wrong')
    n_fail, _ = failures_in_a_row(log)
    if n_fail >= REPEAT:
        print('next: find the cause of the repeated failure before another run')
    elif since >= PLATEAU:
        print(f'next: {since} tries without a gain. Change the structure (other layout or algorithm), not a parameter.')
    else:
        print('next: one new idea, one change, against the best spec above')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('init')
    i.add_argument('flow'); i.add_argument('--score', required=True); i.add_argument('--base', required=True)
    i.add_argument('--check'); i.add_argument('--screen'); i.add_argument('--direction', choices=['lower', 'higher'], default='lower')
    i.add_argument('--reps', type=int, default=3); i.add_argument('--min-gain', type=float, default=0.0)
    i.add_argument('--timeout', type=int, default=3600)
    t = sub.add_parser('try')
    t.add_argument('flow'); t.add_argument('spec', nargs='+'); t.add_argument('--why', required=True); t.add_argument('--fixed')
    for name in ('status', 'note', 'approve'):
        s = sub.add_parser(name)
        s.add_argument('flow')
        if name == 'note':
            s.add_argument('text')
    a = p.parse_args()
    if a.cmd == 'init':
        return init(a)
    flow = Path(a.flow)
    if not (flow / '_state.json').exists():
        die(f'no state in {flow}; run init first (a missing ledger is never treated as a fresh start)')
    if a.cmd == 'note':
        with open(flow / 'notes.md', 'a') as f:
            f.write(' '.join(a.text.split()) + '\n')
        return
    if a.cmd == 'approve':
        if not sys.stdin.isatty():
            die('approve is for the owner, at a terminal')
        st = json.loads((flow / '_state.json').read_text())
        st['harness_sha'] = harness_hash([st['score'], st.get('check'), st.get('screen')])
        return save(flow / '_state.json', st)
    if a.cmd == 'status':
        return status(flow, json.loads((flow / '_state.json').read_text()))
    with open(flow / '.lock', 'w') as lock:          # one measurement at a time per flow
        fcntl.flock(lock, fcntl.LOCK_EX)
        close_interrupted(flow)
        attempt(a, flow, json.loads((flow / '_state.json').read_text()))


if __name__ == '__main__':
    main()
