#!/usr/bin/env python3
"""shapes.py PROGRAM --arm '[VAR=x ...] [args ...]' [--arm ...]: forecast each shape on the CPU simulator and rank them.
All shapes must do the SAME work; this tool cannot check that. It gives a shortlist, the cards decide inside it.
--arms FILE      one arm per line instead of --arm            --kernel TEXT  count only kernels whose name contains TEXT
--per-kernel     the kernels of each run are the shapes (one program that launches several variants)
--jobs N (2, at most 4)   --cwd DIR   --tie 0.03   --timeout SEC (900)"""
import argparse, json, os, re, shlex, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

FORECAST = os.environ.get('SHAPES_FORECAST', '/srv/dev/projects/irongate/sim/forecast')
# Measured 2026-12-28 on 501 same-work pairs from the cards (vj-shared/reports/shapes.md): how often the forecast order was right
TIE, BIG = 0.03, 0.10


def run(arm, a):
    """one forecast -> (summary or None, reason)"""
    words = shlex.split(arm)
    env = dict(os.environ)
    while words and re.match(r'[A-Za-z_]\w*=', words[0]):
        k, v = words.pop(0).split('=', 1)
        env[k] = v
    with tempfile.TemporaryDirectory() as d:
        env['SUMMARY'] = out = os.path.join(d, 'summary.json')
        try:
            r = subprocess.run([FORECAST, a.program, *words], env=env, cwd=a.cwd, capture_output=True, text=True, timeout=a.timeout)
        except subprocess.TimeoutExpired:
            return None, f'no result after {a.timeout} s (the simulator pauses while a whole model runs on the cards)'
        try:
            s = json.load(open(out))
        except (OSError, ValueError):
            return None, f'no summary, rc={r.returncode}: {(r.stdout+r.stderr)[-300:].strip()}'
    bad = [f'{k}={s[k]}' for k in ('rc', 'stopped', 'failed', 'warnings') if s.get(k)]
    return (None, 'forecast invalid: '+' '.join(bad)) if bad or r.returncode else (s, '')


def candidates(arms, results, a):
    """-> ([(label, us)], [(label, why)], model versions)"""
    good, bad, versions = [], [], set()
    for arm, (s, why) in zip(arms, results):
        if not s:
            bad.append((arm, why))
            continue
        versions.add(s['model'])
        ks = {n: k['us']*(1 if a.per_kernel else k['runs']) for n, k in s['kernels'].items() if a.kernel in n}
        if not ks:
            bad.append((arm, f'no kernel contains "{a.kernel}"'))
        elif a.per_kernel:
            good += [(f'{arm} :: {n}' if len(arms) > 1 else n, us) for n, us in ks.items()]
        else:
            good.append((arm, sum(ks.values())))
    return good, bad, versions


def report(good, tie):
    good = sorted(good, key=lambda x: x[1])
    best = good[0][1]
    lines = []
    for label, us in good:
        gap = us/best-1
        word = 'fastest forecast' if us == best else 'TIE, settle on cards' if gap <= tie else 'likely slower (about 8 of 10 right)' if gap <= BIG else 'slower (about 9 of 10 right)'
        lines.append(f'{us:10.2f} us  {100*gap:+6.1f} %  {word:36} {label}')
    short = [label for label, us in good if us/best-1 <= tie]
    lines.append(f'Card test: {len(short)} of {len(good)} shapes ({"; ".join(short)})' if len(short) > 1 else
                 f'One shape leads by more than {100*tie:.0f} %: {short[0]}. Still confirm on the cards before it goes live.')
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('program')
    p.add_argument('--arm', action='append', default=[])
    p.add_argument('--arms')
    p.add_argument('--kernel', default='')
    p.add_argument('--per-kernel', action='store_true')
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--cwd')
    p.add_argument('--tie', type=float, default=TIE)
    p.add_argument('--timeout', type=int, default=900)
    a = p.parse_args(argv)
    arms = a.arm+[l.strip() for l in (open(a.arms) if a.arms else []) if l.strip() and not l.startswith('#')]
    arms = arms or ['']
    a.program = os.path.abspath(a.program) if os.path.exists(a.program) else a.program
    with ThreadPoolExecutor(max(1, min(a.jobs, 4))) as pool:
        results = list(pool.map(lambda x: run(x, a), arms))
    good, bad, versions = candidates(arms, results, a)
    for arm, why in bad:
        print(f'LEFT OUT [{arm}]: {why}')
    if len(versions) > 1:
        print(f'STOP: the simulator changed between the runs ({", ".join(sorted(versions))}); run again')
        return 2
    if not good:
        return 1
    print(f'simulator {versions.pop()}; all shapes must do the same work')
    print(report(good, a.tie))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
