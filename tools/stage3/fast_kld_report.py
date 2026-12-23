#!/usr/bin/env python3
"""CPU-only full-vocabulary VJLG comparison. All logarithms are natural."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.getenv('VJ_REPO_ROOT') or str(Path(__file__).resolve().parents[2]))
from eval import kld


def load(path):
    with open(path, 'rb') as f:
        if f.read(4) != b'VJLG':
            raise ValueError(f'{path}: expected VJLG')
    rows = kld.load_dump(path)
    x = np.stack([np.asarray(r['logits']) for r in rows])
    if not np.isfinite(x).all():
        raise ValueError(f'{path}: nonfinite logits')
    return x


def suite_key(path, n):
    log = Path(str(path)+'.jsonl')
    if not log.exists():
        return None
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    try:
        if len(entries) != n+1 or 'command' not in entries[0]:
            raise ValueError(f'{log}: incomplete suite log')
        return [(e['domain'], e['prompt'], e['response']['prompt_tokens']) for e in entries[1:]]
    except (KeyError, TypeError) as err:
        raise ValueError(f'{log}: invalid suite log') from err


def dist(x):
    z = x.astype(np.float64)
    z -= z.max()
    p = np.exp(z)
    s = p.sum()
    return z - math.log(s), p / s


def top5(x):
    # Resolve kth-place ties by increasing token ID, including uniform rows.
    k = min(5, len(x))
    cutoff = np.partition(x, -k)[-k]
    ids = np.flatnonzero(x > cutoff)
    return set(ids) | set(np.flatnonzero(x == cutoff)[:k-len(ids)])


def bucket(mass):
    return 'high' if mass > .995 else 'medium' if mass >= .95 else 'chaotic'


def ppl_delta(a, b):
    if a == b:
        return 0.0
    try:
        return math.exp(b) - math.exp(a)
    except OverflowError:
        return None


def compare(ref, cand, targets=None, mask=None):
    if ref.shape != cand.shape:
        raise ValueError(f'shape mismatch {ref.shape} vs {cand.shape}')
    n, v = ref.shape
    if targets is not None and (not isinstance(targets, list) or len(targets) != n or
                                any(type(t) is not int or not 0 <= t < v for t in targets)):
        raise ValueError('targets must be one valid next-token ID per row')
    if mask is None:
        mask = [True] * n
    if not isinstance(mask, list) or len(mask) != n or not all(type(m) is bool for m in mask) or not any(mask):
        raise ValueError('mask must be one boolean per row, retaining at least one row')
    rows = []
    for i, (x, y) in enumerate(zip(ref, cand)):
        if not mask[i]:
            continue
        lp, p = dist(x)
        lq, q = dist(y)
        mass = min(1., float(np.partition(p, -min(256, v))[-256:].sum()))
        kl = max(0., float((p * (lp-lq)).sum()))
        mixture = (p+q)*.5
        lm = np.log(mixture, out=np.zeros_like(p), where=mixture > 0)
        js = max(0., float(.5*((p*(lp-lm)).sum() + (q*(lq-lm)).sum())))
        if kl == 0 and np.array_equal(lp, lq):
            js = 0.
        a, b = top5(x), top5(y)
        h = float(-(p*lp).sum())
        rows.append(dict(index=i, mass256=mass, bucket=bucket(mass), kld=kl, jsd=js,
                         top1_pct=100*int(x.argmax() == y.argmax()), top5_pct=100*len(a & b)/len(a),
                         ref_nll=h if targets is None else float(-lp[targets[i]]),
                         cand_nll=h+kl if targets is None else float(-lq[targets[i]])))

    def summary(group):
        subset = [r for r in rows if group == 'overall' or r['bucket'] == group]
        def mean(key):
            return math.fsum(r[key] for r in subset)/len(subset) if subset else None
        result = {k: mean(k) for k in ('kld', 'jsd', 'top1_pct', 'top5_pct')}
        result.update(n=len(subset), ppl_delta=ppl_delta(mean('ref_nll'), mean('cand_nll')) if subset else None)
        return result
    return {'groups': {g: summary(g) for g in ('overall', 'high', 'medium', 'chaotic')}, 'rows': rows}


def rank(results, baseline):
    first = next(iter(results.values()))['groups']
    group = 'high' if first['high']['n'] else 'overall'
    scores = {name: r['groups'][group]['kld'] for name, r in results.items()}
    winners = [name for name, score in scores.items() if math.isclose(score, min(scores.values()), abs_tol=1e-14)]
    text = (f'Smartest by teacher fidelity only ({group}, n={first[group]["n"]}): ' + ', '.join(winners)
            if len(scores) > 1 else 'One candidate; no comparative ranking.')
    if not first['high']['n']:
        text += ' No high-confidence rows; overall is exploratory.'
    if baseline:
        if baseline not in scores:
            raise ValueError('baseline must match a candidate name')
        for name, r in results.items():
            r['reduction_pct'] = {}
            for g, stats in r['groups'].items():
                base = results[baseline]['groups'][g]['kld']
                r['reduction_pct'][g] = 100*(1-stats['kld']/base) if base else None
            if name != baseline:
                pct = r['reduction_pct'][group]
                change = 'undefined (zero baseline)' if pct is None else f'{pct:.2f}%'
                text += f' {name}: {change} {group} KLD reduction vs {baseline}.'
    return text


def markdown(report):
    lines = ['# Teacher fidelity', '', report['verdict'], '', 'PPL: '+report['ppl_mode']+'. Divergences in nats. Top-5 = set overlap.', '',
             '|Candidate|Rows|N|KLD|JSD|Top-1 %|Top-5 %|ΔPPL|KL reduction % vs '+(report['baseline'] or '—')+'|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, result in report['candidates'].items():
        for g, s in result['groups'].items():
            vals = [s[k] for k in ('kld','jsd','top1_pct','top5_pct','ppl_delta')] + [result.get('reduction_pct',{}).get(g)]
            lines.append(f'|{name}|{g}|{s["n"]}|' + '|'.join('—' if x is None else f'{x:.7g}' for x in vals)+'|')
    return '\n'.join(lines)+'\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--cand', action='append', required=True, metavar='[NAME=]FILE')
    ap.add_argument('--baseline', help='candidate name, e.g. Recipe D')
    for key in ('targets', 'mask', 'json', 'md'):
        ap.add_argument('--'+key, type=Path)
    args = ap.parse_args()
    try:
        ref = load(args.ref)
        key = suite_key(args.ref, len(ref))
        targets = json.loads(args.targets.read_text()) if args.targets else None
        mask = json.loads(args.mask.read_text()) if args.mask else None
        results = {}
        for spec in args.cand:
            name, sep, path = spec.partition('=')
            if not sep:
                name, path = Path(spec).stem, spec
            if not name or name in results or any(c in name for c in '|\r\n'):
                raise ValueError(f'invalid or duplicate candidate name {name!r}')
            if suite_key(path, len(ref)) != key:
                raise ValueError('missing or mismatched suite sidecars (prompt order or token counts)')
            results[name] = compare(ref, load(path), targets, mask)
            results[name]['file'] = path
        report = dict(reference=args.ref, vocab=ref.shape[1], input_rows=len(ref), baseline=args.baseline,
                      ppl_mode='teacher cross-entropy proxy' if targets is None else 'observed next-token IDs',
                      verdict=rank(results, args.baseline), candidates=results)
        raw = json.dumps(report, indent=2, allow_nan=False)+'\n'
        if args.json:
            args.json.write_text(raw)
        if args.md:
            args.md.write_text(markdown(report))
        if not args.json and not args.md:
            print(raw, end='')
    except (OSError, ValueError) as err:
        ap.error(str(err))


if __name__ == '__main__':
    main()
