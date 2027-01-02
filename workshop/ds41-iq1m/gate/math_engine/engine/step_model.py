"""What a claimed saving does to the whole step, learnt from catalogs/STEP_HISTORY.json.

Advisory at merge, enforced at card admission. A kind gets a factor (median of measured / claimed) and a range (worst and best seen).
Kinds with no measured step keep factor 1 and say so. Run `python3 -m engine.step_model` for the errors and the backward test,
`... price OP LAYERS DELTA_US [--launches N] [--basis probe|forecast]` for one idea.
"""
import json
import re
import statistics
import sys
from pathlib import Path

HISTORY = Path(__file__).resolve().parents[1]/'catalogs/STEP_HISTORY.json'
KINDS = ('chain', 'kernel', 'kernel_small', 'kernel_few_layers', 'placement')
SMALL_US, FEW_LAYERS = 10.0, 20
LAUNCH_US = 4.7  # per launch removed from the chain, three cards (mode table: 960 launches, 4.49 ms)
CHAIN_WORDS = re.compile(r'launch|replay|pipeline|chain|p2p|sync|wait|push|offload|union_skip|mode_table|reorder|overlap|handover|copy|prepare')
PLACE_WORDS = re.compile(r'expert_slots')  # placement in card memory: more experts from RAM stay on the cards. Says nothing about kernels.


def load(path=HISTORY):
    return json.loads(Path(path).read_text())


def kind_of(op, layers, delta_us):
    """A routed-expert kernel of a rare format and a kernel that saves little per layer are classes of their own."""
    if PLACE_WORDS.search(op):
        return 'placement'
    if CHAIN_WORDS.search(op):
        return 'chain'
    if op in ('gate_up', 'down') and layers <= FEW_LAYERS:
        return 'kernel_few_layers'
    return 'kernel_small' if abs(delta_us) < SMALL_US else 'kernel'


def claimed(e):
    """What was booked for a measured step: the probe number if one existed, else the forecast."""
    return e['probe_us'] if e['probe_us'] is not None else e['forecast_us']


def fitted(whole, kind):
    # Prefer the observed bundle to synthetic splits by subtraction. Only use
    # replacements present in this training fold (no look-ahead in backtests).
    replaced = {old for e in whole for old in e.get('supersedes', ())}
    return [e for e in whole if e['kind'] == kind and 'not_fitted' not in e
            and e.get('id') not in replaced]


def factors(whole, pairs, rule=True):
    """{kind: {probe: (mid, low, high, n), forecast: ...}}. 'probe' scales a kernel probe to the step,
    'forecast' additionally scales an unmeasured forecast to what the probe will show."""
    out = {}
    for k in KINDS:
        step = [e['whole_us']/claimed(e) for e in fitted(whole, k)]
        # a few-layer kernel is probed like any other kernel
        probe = [m/f for _, pk, f, m in pairs if pk == ('kernel' if k == 'kernel_few_layers' else k)]
        s = (statistics.median(step), min(step), max(step), len(step)) if step else (1.0, 0.0, 1.0, 0)
        p = statistics.median(probe) if probe else 1.0
        p = min(1.0, p)  # an unmeasured forecast is never scaled up
        out[k] = dict(probe=s, forecast=(s[0]*p, s[1]*p, s[2]*p, s[3]))
    # One measurement cannot bound a class from below; small kernels have been measured slower in the step.
    for k, v in out.items():
        for b, (m, lo, hi, n) in v.items():
            if n < 2:
                v[b] = (m, min(lo, 0.0), max(hi, 1.0), n)
    # Code size, cold instruction cache and fusion decide small kernels, and no probe shows them: promise nothing.
    v = out['kernel_small']
    for b, (m, lo, hi, n) in list(v.items()) if rule else ():
        v[b] = (0.0, min(lo, -1.0), hi, n)
    return out


def predict(parts, history=None, *, slug=None):
    """parts: the impact parts of a proof, optionally with kind, basis ('probe' or 'forecast') and launches (removed per step)."""
    h = history or load()
    f = factors(h['whole_step'], h['probe'])
    # Failed probes are not measured zero-duration steps. Deny only the
    # specific refuted operation; never train unrelated kernels on a failure.
    rejected = [e for e in h.get('refuted_probes', []) if e['credit_us'] == 0]
    refused = {e['op'] for e in rejected if e.get('op')}
    refused_slug = any(e['id'] == slug for e in rejected)
    mid = low = high = 0.0
    rows = []
    for q in parts:
        n, d = q['layers'], q['delta_us']
        kind = q.get('kind') or kind_of(q['op'], n, d)
        if kind not in KINDS:
            raise ValueError(f'kind {kind!r} is not one of {KINDS}')
        basis = q.get('basis', 'forecast')
        m, lo, hi, seen = f[kind][basis]
        # A measured forecast for this operation can only lower generic
        # credit, never admit a proposal that the class estimate refused.
        observed = [e['whole_us']/e['forecast_us'] for e in h['whole_step']
                    if e.get('op') == q['op'] and 'not_fitted' not in e and e.get('forecast_us')]
        if observed and basis == 'forecast' and d > 0:
            m = min(m, statistics.median(observed))
            lo = min(lo, min(observed))
        launch = q.get('launches', 0)*LAUNCH_US
        a, b, c = (x*n*d for x in (m, lo, hi))
        if b > c:
            b, c = c, b
        if refused_slug or q['op'] in refused:
            a, b, c = (min(0.0, x+launch) for x in (a, b, c))
            launch = 0.0
        mid += a+launch
        low += b+launch
        high += c+launch
        rows.append(dict(op=q['op'], kind=kind, booked_us=n*d, expected_us=a+launch, seen=seen))
    return dict(expected_us=mid, low_us=low, high_us=high, parts=rows)


def backtest(history=None, split=None, eras=None):
    """Fit the step factors on the first `split` measurements, judge on the rest; and leave one out."""
    h = history or load()
    w = [e for e in h['whole_step'] if eras is None or e.get('era', 'iq1s') in eras]
    split = len(w)//2 if split is None else split

    def one(e, train):
        m, f = (factors(train, [], rule)[e['kind']]['probe'][0] for rule in (True, False))
        return dict(id=e['id'], kind=e['kind'], measured=e['whole_us'], booked=claimed(e), model=m*claimed(e), fit=f*claimed(e))

    def score(rows):
        n = len(rows)
        return dict(n=n, **{f'mae_{k}': sum(abs(r[k]-r['measured']) for r in rows)/n for k in ('booked', 'fit', 'model')},
                    **{f'bias_{k}': sum(r[k]-r['measured'] for r in rows)/n for k in ('booked', 'fit', 'model')})
    held = [one(e, w[:split]) for e in w[split:]]
    loo = [one(e, w[:i]+w[i+1:]) for i, e in enumerate(w)]
    return dict(held_out=held, held_out_score=score(held), leave_one_out=loo, leave_one_out_score=score(loo))


def report(history=None):
    h = history or load()
    out = ['kind                n  claimed->step: median (worst..best)   error us (mean |claim-measured|)  bias us']
    for k in KINDS:
        es = fitted(h['whole_step'], k)
        if not es:
            continue
        r = [e['whole_us']/claimed(e) for e in es]
        err = [claimed(e)-e['whole_us'] for e in es]
        out.append(f'{k:18}{len(es):3}  {statistics.median(r):5.2f} ({min(r):5.2f}..{max(r):5.2f})'
                   f'{sum(map(abs, err))/len(err):30.0f}{sum(err)/len(err):20.0f}'+('   one entry' if len(es) == 1 else ''))
    out.append('\nforecast -> kernel probe (us per layer)')
    for k in ('chain', 'kernel', 'kernel_small'):
        ps = [(f, m) for _, pk, f, m in h['probe'] if pk == k]
        r = [m/f for f, m in ps]
        out.append(f'{k:18}{len(ps):3}  median {statistics.median(r):5.2f}  refuted (<=0): {sum(x <= 0 for x in r)}')
    for label, b, name in [(label, backtest(h, eras=e), name) for label, e in (('all', None), ('IQ1_S only', ('iq1s',))) for name in ('held_out', 'leave_one_out')]:
        s = b[name+'_score']
        out.append(f'\n{label} {name}: n={s["n"]}  mean |error| / bias, us: ' + ', '.join(f'{k} {s["mae_"+k]:.0f} / {s["bias_"+k]:+.0f}' for k in ('booked', 'fit', 'model'))
                   + '   (fit = factors alone; model = fit + the no-credit rule for small kernels, chosen knowing attn v3)')
        out += [f'  {r["id"]:24}{r["kind"]:18} booked {r["booked"]:6.0f} fit {r["fit"]:6.0f} model {r["model"]:6.0f} measured {r["measured"]:6.0f}' for r in b[name]]
    return '\n'.join(out)


def main(argv):
    if not argv:
        print(report())
        return 0
    if argv[0] != 'price' or len(argv) < 4:
        print(__doc__)
        return 1
    q = dict(op=argv[1], layers=int(argv[2]), delta_us=float(argv[3]))
    for flag, key, typ in (('--launches', 'launches', int), ('--basis', 'basis', str), ('--kind', 'kind', str)):
        if flag in argv:
            q[key] = typ(argv[argv.index(flag)+1])
    print(json.dumps(predict([q])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
