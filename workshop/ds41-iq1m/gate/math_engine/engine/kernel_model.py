"""Time of one kernel on one MI50, fitted to card measurements of several models (catalogs/KERNEL_OBS.json). Nothing here knows a model:
the inputs are bytes, weights, format, rows and launches of a call, so it works for every model on these cards.

  dense      us = launches*t0 + bytes/rate + (rows-1)*(weights*row + fixed) + (Q4_K, Q5_K, Q6_K: weights*unpack)
             row is a different constant for int8 dot products ("arith": "int8") and for FP32 products (default)
  iq_expert  us = launches*t0 + weights*rows / speed of the format
The instruction count is not a term on purpose: six kernels with fewer instructions saved nothing (catalogs/LESSONS.json).

  python3 -m engine.kernel_model fit                                 fit again, print the errors, each model also predicted without its own data
  python3 -m engine.kernel_model time FORMAT WEIGHTS BYTES [ROWS]    one kernel
  python3 -m engine.kernel_model saving '{"launches": 2, "bytes": 0}' what a change can save per layer
Range: Q8_0, Q5_K, Q6_K dense from 0.2 to 285 MB per call, 1 to 32 rows; IQ formats at 12 to 280 M weights. Not covered: sparse attention, copies between cards, host work.
"""
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

CAT = Path(__file__).resolve().parents[1]/'catalogs'
NAMES = ('t0', 'per_byte', 'row_weight_fp32', 'row_weight_int8', 'per_row', 'unpack_weight')
PACKED = ('Q4_K', 'Q5_K', 'Q6_K')
# Benches of 2026-12-22 from before the Qwen4 engine was tuned (same bytes 5.0 and 10.9 us). Not fitted, but reported: how far they are off.
EARLY = ('qwen4',)
MAX_BYTES_PER_US = 955e3        # fastest stream ever measured on one of these cards


def terms(o):
    w, more, int8 = o.get('weights', 0), o.get('rows', 1)-1, o.get('arith') == 'int8'
    return [o.get('launches', 1), o.get('bytes', 0), more*w*(not int8), more*w*int8, more, w*(o.get('format') in PACKED)]


def solve(obs):
    """Non-negative fit of the relative error, few terms, weighted so that single odd kernels do not pull it (absolute errors)."""
    import numpy as np
    a = np.array([terms(o) for o in obs], float)/np.array([o['us'] for o in obs])[:, None]
    weight, x = np.ones(len(obs)), None
    for _ in range(25):
        best = None
        for n in range(1, a.shape[1]+1):
            for cols in itertools.combinations(range(a.shape[1]), n):
                if 1 not in cols:
                    continue
                s = a[:, cols]*weight[:, None]
                if np.linalg.matrix_rank(s) < n:
                    continue
                y = np.linalg.lstsq(s, weight, rcond=None)[0]
                if (y < 0).any() or y[cols.index(1)] < 1/MAX_BYTES_PER_US:
                    continue
                e = float(((s@y-weight)**2).sum())
                if best is None or e < best[0]-1e-12:
                    full = np.zeros(a.shape[1])
                    full[list(cols)] = y
                    best = e, full
        x = best[1]
        weight = 1/np.sqrt(np.maximum(abs(a@x-1), .02))
    return [float(v) for v in x]


def load():
    return json.loads((CAT/'KERNEL_FIT.json').read_text())


def dense_us(o, c):
    return sum(x*t for x, t in zip(c, terms(o)))


def expert_speed(form, rows, fit):
    """Tera weight-rows per second when one expert serves this many rows: unpacking is shared, so more rows are far cheaper.
    Between measured row counts the logarithm is interpolated; a format without own measurement gets the slowest of the measured ones."""
    one, table = fit['speed'].get(form), json.loads((CAT/'ROWS_SPEED.json').read_text())['speed']
    if rows <= 1 and one:
        return one
    own = table.get(form) or {r: min(t[r] for t in table.values() if r in t) for r in ('2', '4', '8', '16')}
    pts = sorted({1.0: one or own.get('1', 0.646), **{float(r): v for r, v in own.items() if r != '1'}}.items())
    for (r0, v0), (r1, v1) in zip(pts, pts[1:]):
        if rows <= r1:
            return v0*(v1/v0)**(math.log(max(rows, 1)/r0)/math.log(r1/r0))
    return pts[-1][1]


def expert_us(o, fit):
    """rows: rows per expert (six rows of a step mostly use different experts, there it is about 1.6)."""
    rows = o.get('rows', 1)
    return o.get('launches', 1)*fit['dense'][0]+o['weights']*rows/(expert_speed(o['format'], rows, fit)*1e6)


def kernel_us(o, fit=None):
    """(us, relative error to expect) or ValueError when the format was never measured."""
    fit = fit or load()
    if o['format'] in fit['speed']:
        return expert_us(o, fit), fit['error']['iq_expert']
    if o['format'] not in ('Q8_0',)+PACKED:
        raise ValueError(f'format {o["format"]} has no measured kernel; measure one and print a COST line (tools/build_kernel_obs.py)')
    return dense_us(o, fit['dense']), fit['error']['dense']


def saving_us(change, fit=None):
    """Per layer: launches removed, bytes no longer read, weights no longer unpacked (with format). Never more than physics gives."""
    fit = fit or load()
    if not set(change) <= {'launches', 'bytes', 'weights', 'format', 'rows', 'arith'} or not any(change.get(k) for k in ('launches', 'bytes', 'weights')):
        raise ValueError('change needs launches, bytes or weights per layer (and format, rows)')
    if any(isinstance(change.get(k), bool) or not isinstance(change.get(k, 0), (int, float)) or change.get(k, 0) < 0 for k in ('launches', 'bytes', 'weights', 'rows')):
        raise ValueError('change: numbers >= 0')
    if change.get('format') in fit['speed']:
        return change.get('launches', 0)*fit['dense'][0]+change.get('weights', 0)*change.get('rows', 1)/(fit['speed'][change['format']]*1e6)
    c = list(fit['dense'])
    c[NAMES.index('per_row')] = 0.0     # the rows stay
    return dense_us({**change, 'launches': change.get('launches', 0)}, c)


def old_rule(o):
    return max(o['bytes']/839709, 2*o['weights']*o['rows']/53.6e6)+4.5*o['launches']


def fit_all(obs):
    dense, iq = ([o for o in obs if o['cls'] == c and o['model'] not in EARLY] for c in ('q8_dense', 'iq_expert'))
    early = [o for o in obs if o['model'] in EARLY and o['cls'] == 'q8_dense']
    c = solve(dense)
    rel = lambda us, o: abs(us/o['us']-1)
    def rate(some):
        return statistics.median(o['weights']*o['rows']/max(.2*o['us'], o['us']-o['launches']*c[0])/1e6 for o in some)
    speed = {f: rate([o for o in iq if o['format'] == f]) for f in sorted({o['format'] for o in iq})}
    one_out = [rel(dense_us(o, solve(dense[:i]+dense[i+1:])), o) for i, o in enumerate(dense)]
    iq_err = []
    for f in speed:
        s = [o for o in iq if o['format'] == f]
        for i, o in enumerate(s):
            if len(s) > 1:
                r = rate(s[:i]+s[i+1:])
                iq_err.append(rel(o['launches']*c[0]+o['weights']*o['rows']/r/1e6, o))
    others = {}
    for m in sorted({o['model'] for o in dense}):
        # a model whose format nobody else measured cannot be predicted from the others
        test = [o for o in dense if o['model'] == m and any(p['format'] == o['format'] and p['model'] != m for p in dense)]
        t = solve([o for o in dense if o['model'] != m])
        others[m] = dict(n=len(test), new=statistics.mean(rel(dense_us(o, t), o) for o in test), old=statistics.mean(rel(old_rule(o), o) for o in test))
    return dict(what='written by python3 -m engine.kernel_model fit', dense=c, names=NAMES, speed=speed,
                error=dict(dense=statistics.mean(one_out), iq_expert=statistics.mean(iq_err)), error_median=statistics.median(one_out), error_median_expert=statistics.median(iq_err),
                old_rule_error=dict(dense=statistics.mean(rel(old_rule(o), o) for o in dense), iq_expert=statistics.mean(rel(old_rule(o), o) for o in iq)),
                without_own_model=others, early_not_fitted={'models': list(EARLY), 'n': len(early), 'error': statistics.mean(rel(dense_us(o, c), o) for o in early) if early else None}, n=dict(dense=len(dense), iq_expert=len(iq)))


def main(a):
    if a[:1] == ['fit']:
        r = fit_all(json.loads((CAT/'KERNEL_OBS.json').read_text()))
        (CAT/'KERNEL_FIT.json').write_text(json.dumps(r, indent=1)+'\n')
        print(json.dumps(r, indent=1))
    elif a[:1] == ['time'] and len(a) >= 4:
        us, e = kernel_us(dict(format=a[1], weights=float(a[2]), bytes=float(a[3]), rows=int(a[4]) if len(a) > 4 else 1, launches=1))
        print(f'{us:.1f} us, usual error {100*e:.0f}%')
    elif a[:1] == ['saving'] and len(a) == 2:
        print(f'{saving_us(json.loads(a[1])):.2f} us per layer')
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
