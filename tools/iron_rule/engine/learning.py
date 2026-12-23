"""Silicon feedback: what live runs teach the Iron Rule.

An append-only, hash-chained ledger of live outcomes corrects FORECASTS only. It never edits a sealed spec, never
changes a verdict and never turns DISPROVED into PROVED: physics bounds stay fixed, expectations learn.

Model, per mechanism class: measured_delta = r * predicted_delta. r starts at 1 (trust the formula) with sd PRIOR_SD.
Each usable run is one observation of r with variance IDEA_SD^2 + (noise_ms/predicted)^2, combined by the standard
normal update. Few or noisy runs therefore move r only a little, and the interval stays wide.
"""
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re

from .schema import strict_loads

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT/'catalogs/SILICON_LEDGER.jsonl'
PRIOR_SD, IDEA_SD, Z80 = 0.5, 0.35, 1.2816
MIN_PREDICTED_MS = 0.05
MECHANISMS = ('fusion_chain', 'async_bar0_overlap', 'format_requant', 'dynamic_k', 'kernel_delta', 'persistent_engine',
              'speculation', 'host_path', 'none')
CAUSES = ('idea', 'engine', 'hardware', 'harness', 'unknown')
FIELDS = dict(id=str, date=str, mechanism=str, workload=str, outcome=str, evidence=str, lesson=str)
OPTIONAL = ('predicted_delta_ms', 'predicted_before_run', 'control_ms', 'candidate_ms', 'paired', 'noise_ms',
            'failure', 'flags', 'usable', 'why_unusable', 'supersedes', 'evidence_sha256')


class LedgerError(ValueError):
    """The ledger was edited or truncated in the middle."""


def _digest(prev, seq, entry):
    return hashlib.sha256(json.dumps([prev, seq, entry], sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _num(e, name, positive=False):
    v = e.get(name)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or (positive and v <= 0):
        raise ValueError(f'{name}: finite{" positive" if positive else ""} number required')
    return float(v)


def validate(e):
    if not isinstance(e, dict):
        raise ValueError('observation must be an object')
    unknown = set(e) - set(FIELDS) - set(OPTIONAL)
    if unknown:
        raise ValueError(f'unknown fields {sorted(unknown)}')
    for k, t in FIELDS.items():
        if not isinstance(e.get(k), t) or not e[k].strip():
            raise ValueError(f'{k}: non-empty string required')
    if not re.fullmatch(r'\d{4}-\d\d-\d\d', e['date']):
        raise ValueError('date: YYYY-MM-DD required')
    if e['mechanism'] not in MECHANISMS:
        raise ValueError(f'mechanism must be one of {MECHANISMS}')
    if e['outcome'] not in ('completed', 'failed'):
        raise ValueError('outcome must be completed or failed')
    for k in ('paired', 'usable', 'predicted_before_run'):
        if k in e and not isinstance(e[k], bool):
            raise ValueError(f'{k}: boolean required')
    _num(e, 'predicted_delta_ms')
    if (_num(e, 'control_ms', True) is None) != (_num(e, 'candidate_ms', True) is None):
        raise ValueError('control_ms and candidate_ms belong together')
    if e.get('control_ms') is not None and _num(e, 'noise_ms', True) is None:
        raise ValueError('a measurement needs noise_ms (run-to-run sd of the delta)')
    f = e.get('failure')
    if e['outcome'] == 'failed':
        if not isinstance(f, dict) or set(f) != {'kind', 'cause', 'where'} or f['cause'] not in CAUSES or \
                not all(isinstance(v, str) and v for v in f.values()):
            raise ValueError(f'failed runs need failure {{kind, cause, where}} with cause in {CAUSES}')
    elif f is not None:
        raise ValueError('completed runs carry no failure')
    if e.get('usable') is False and not e.get('why_unusable'):
        raise ValueError('why_unusable required')
    if not isinstance(e.get('flags', []), list) or not all(isinstance(x, str) for x in e.get('flags', [])):
        raise ValueError('flags: list of strings')
    return e


def load(path=LEDGER):
    """All rows, oldest first. A row whose hash does not chain means the file was edited."""
    path, rows, prev = Path(path), [], ''
    if not path.exists():
        return rows
    for n, line in enumerate(path.read_text().splitlines()):
        try:
            row = strict_loads(line)
            ok = row['seq'] == n and row['prev'] == prev and row['sha256'] == _digest(prev, n, row['entry'])
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise LedgerError(f'{path.name} line {n+1}: hash chain broken')
        prev = row['sha256']
        rows.append(row['entry'])
    return rows


def _live(rows):
    gone = {e['supersedes'] for e in rows if e.get('supersedes')}
    return [e for e in rows if e['id'] not in gone]


def _evidence_file(e):
    p = Path(e['evidence'])
    return p if p.is_absolute() else ROOT/p


def record(entries, path=LEDGER):
    """Validate everything first, then append all or nothing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        rows = load(path)
        ids, out = {e['id'] for e in rows}, []
        prev = _last_hash(path)
        for e in entries:
            e = validate(dict(e))
            if e['id'] in ids:
                raise ValueError(f"{e['id']} is already recorded; use a new id with supersedes to correct it")
            if e.get('supersedes') and e['supersedes'] not in ids:
                raise ValueError(f"supersedes unknown id {e['supersedes']}")
            src = _evidence_file(e)
            if not src.is_file():
                raise ValueError(f'evidence file not found: {src}')
            e['evidence_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
            seq = len(rows) + len(out)
            sha = _digest(prev, seq, e)
            out.append(json.dumps(dict(seq=seq, prev=prev, entry=e, sha256=sha), sort_keys=True, allow_nan=False))
            ids.add(e['id'])
            prev = sha
        f.write(''.join(line + '\n' for line in out))
    return len(out)


def _last_hash(path):
    lines = Path(path).read_text().splitlines()
    return strict_loads(lines[-1])['sha256'] if lines else ''


def _ratio(e):
    """(observed r, variance) or None if this run cannot teach a ratio."""
    p = e.get('predicted_delta_ms')
    if e['outcome'] != 'completed' or e.get('usable') is False or p is None or e.get('control_ms') is None or \
            abs(p) < MIN_PREDICTED_MS:
        return None
    return (e['candidate_ms'] - e['control_ms'])/p, IDEA_SD**2 + (e['noise_ms']/p)**2


def posterior(rows, mechanism):
    prec, mean, n = 1/PRIOR_SD**2, 1/PRIOR_SD**2, 0
    for e in rows:
        obs = _ratio(e) if e['mechanism'] == mechanism else None
        if obs:
            prec, mean, n = prec + 1/obs[1], mean + obs[0]/obs[1], n + 1
    return dict(r=mean/prec, sd=math.sqrt(1/prec), runs=n)


def mechanisms(p):
    """Classes a proposal relies on."""
    bq = p.get('bounded_quality') or {}
    found = [k for k in ('format_requant', 'dynamic_k') if bq.get(k)]
    kind = p.get('kind', 'kernel_delta')
    return found or [kind if kind in MECHANISMS else 'kernel_delta']


def _measured(e):
    return e['candidate_ms'] - e['control_ms'] if e.get('control_ms') is not None and e.get('usable') is not False else None


def forecast(parts, step_ms=None, accepted=1.0, rows=None, workload=None):
    """parts: [(mechanisms, predicted_delta_ms, flag names)]. Advisory; never a verdict."""
    rows = _live(load() if rows is None else rows)
    raw = math.fsum(d for _, d, _ in parts)
    mean, shared, own, warnings, seen = 0.0, {}, 0.0, [], {}
    for mechs, d, flags in parts:
        for m in mechs:
            seen.setdefault(m, posterior(rows, m))
            shared[m] = shared.get(m, 0.0) + d/len(mechs)
            mean += seen[m]['r']*d/len(mechs)
        own += (IDEA_SD*d)**2
        for e in rows:
            hit = sorted(set(flags) & {x.split('=')[0] for x in e.get('flags', [])})
            if hit and (e['outcome'] == 'failed' or (_measured(e) or 0) > 0):
                warnings.append(f"{', '.join(hit)}: {e['id']} {e['outcome']}: {e['lesson']}")
    for m, post in seen.items():
        ran = [x for x in (_measured(e) for e in rows if e['mechanism'] == m) if x is not None]
        slower = sum(x > 0 for x in ran)
        post.update(live_runs_measured=len(ran), live_runs_slower=slower)
        if not post['runs']:
            warnings.append(f'{m}: no live run with a prediction yet, so this is the uncorrected formula')
        if ran and slower == len(ran):
            warnings.append(f'{m}: every measured live run so far was slower than its control ({slower} of {slower})')
    sd = math.sqrt(own + math.fsum((shared[m]*seen[m]['sd'])**2 for m in seen))
    out = dict(advisory_only=True, formula_delta_ms=raw, learned_delta_ms=mean,
               interval80_ms=[mean - Z80*sd, mean + Z80*sd], mechanisms=seen, warnings=sorted(set(warnings)))
    if workload not in (None, 'raw_m1'):
        out['warnings'].append(f'most lessons come from raw_m1; transfer to {workload} is untested')
    if step_ms:
        rate = lambda d: accepted*1000/(step_ms + d) if step_ms + d > 0 else None
        out.update(formula_tok_s=rate(raw), learned_tok_s=rate(mean),
                   interval80_tok_s=[rate(mean + Z80*sd), rate(mean - Z80*sd)])
    return out


def report(rows=None):
    rows = _live(load() if rows is None else rows)
    tests = []
    for i, e in enumerate(rows):
        if _ratio(e):
            got = e['candidate_ms'] - e['control_ms']
            r = posterior(rows[:i], e['mechanism'])
            tests.append(dict(id=e['id'], mechanism=e['mechanism'], formula_ms=e['predicted_delta_ms'],
                              learned_ms=r['r']*e['predicted_delta_ms'], measured_ms=got, prior_runs=r['runs'],
                              predicted_before_run=e.get('predicted_before_run', False)))
    # Only runs that already had an earlier lesson can show whether learning helps.
    judged = [t for t in tests if t['prior_runs']]
    mae = lambda key: math.fsum(abs(t[key] - t['measured_ms']) for t in judged)/len(judged) if judged else None
    runs = [e for e in rows if not e['id'].startswith('guard-trip-')]
    fails, trips = {}, {}
    for e in rows:
        if e['outcome'] == 'failed':
            t = trips if e['id'].startswith('guard-trip-') else fails
            key = f"{e['failure']['where']}: {e['failure']['kind']}" + ('' if t is trips else f" (cause: {e['failure']['cause']})")
            t[key] = t.get(key, 0) + 1
    return dict(observations=len(rows), runs=len(runs), runs_failed=sum(e['outcome'] == 'failed' for e in runs),
                mechanisms={m: posterior(rows, m) for m in MECHANISMS if any(e['mechanism'] == m for e in rows) and m != 'none'},
                next_run_tests=tests,
                accuracy=dict(runs_judged=len(judged), formula_mean_abs_error_ms=mae('formula_ms'),
                              learned_mean_abs_error_ms=mae('learned_ms'),
                              conclusion='too few repeat runs to say if learning helps' if len(judged) < 5 else
                              'learning helps' if mae('learned_ms') < mae('formula_ms') else 'learning does not help yet'),
                failures=fails, guard_trips=trips, unusable=[e['id'] for e in rows if e.get('usable') is False])


def pending(catalogs=None, rows=None):
    """Live receipts nobody has turned into a lesson yet."""
    rows = load() if rows is None else rows
    used = {_evidence_file(e).name for e in rows}
    return sorted(p.name for p in Path(catalogs or ROOT/'catalogs').glob('*live*.json') if p.name not in used)


def guard_trips(run_dir, rows=None):
    """Card-guard stops not yet in the ledger, as observations."""
    ids = {e['id'] for e in (load() if rows is None else rows)}
    out = []
    for p in sorted(Path(run_dir).glob('TRIPPED.cleared-*')):
        m = re.match(r'(\d+) \[0000:(\w\w):00\.0\] (.+)', p.read_text(errors='replace').strip())
        if not m or f'guard-trip-{m[1]}-{m[2]}' in ids:
            continue
        kind = re.match(r'[a-zA-Z ]*[a-zA-Z]', m[3])
        kind = re.sub(r' (sclk|mclk|T).*', '', kind[0]) if kind else 'other'
        day = __import__('datetime').datetime.fromtimestamp(int(m[1])).strftime('%Y-%m-%d')
        ids.add(f'guard-trip-{m[1]}-{m[2]}')
        out.append(dict(id=f'guard-trip-{m[1]}-{m[2]}', date=day, mechanism='none', workload='any', outcome='failed',
                        evidence=str(p), lesson=m[3][:200],
                        failure=dict(kind=kind, cause='hardware' if kind == 'clock pin' else 'unknown', where=f'card {m[2]}')))
    return out
