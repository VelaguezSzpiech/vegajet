#!/usr/bin/env python3
"""Deterministic discrete sweeps. Each command receives one argv item per spec.

Example: sweep.py --param K=1,2,4 --param WM=8,16 --constraint 'K*WM<=32'
    --strategy lhs --screen 'python3 screen.py' --out report.json

The base defaults to the first feasible grid point. A partial --base fixes
those coordinates when choosing the initial point. Stage 2 always measures
its own baseline. Speedup is a ratio (>1 is better), null for nonpositive
metrics. Queue records are JSON objects with a spec field; the optional
factory command uses `enqueue FLOW SPEC` per winner.
"""
import argparse
import ast
import fcntl
import itertools
import json
import math
import operator
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import tempfile
import time


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
       ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
       ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}


def number(x):
    if type(x) not in (int, float) or (type(x) is int and x.bit_length() > 256) or not math.isfinite(x):
        raise ValueError('expected a finite, bounded number')
    return x


def constraint(text, names):
    """Compile only whitelisted syntax, including unreachable branches."""
    if not isinstance(text, str) or len(text) > 1024:
        raise ValueError('invalid constraint')
    root = ast.parse(text.strip(), mode='eval').body
    if sum(1 for _ in ast.walk(root)) > 128:
        raise ValueError('constraint too complex')

    def build(node):
        if isinstance(node, ast.Name) and node.id in names:
            return operator.itemgetter(node.id)
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) not in (str, bool):
                number(v)
            return lambda env: v
        if isinstance(node, ast.BoolOp):
            fn = all if isinstance(node.op, ast.And) else any
            parts = list(map(build, node.values))
            return lambda env: fn(f(env) for f in parts)
        if isinstance(node, ast.Compare) and all(type(op) in OPS for op in node.ops):
            parts = list(map(build, [node.left, *node.comparators]))
            return lambda env: all(OPS[type(op)](a(env), b(env)) for op, a, b in
                                   zip(node.ops, parts, parts[1:]))
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            part = build(node.operand)
            fn = UNARY[type(node.op)]
            return lambda env: fn(part(env))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = build(node.left), build(node.right)
            fn = OPS[type(node.op)]
            return lambda env: number(fn(number(left(env)), number(right(env))))
        raise ValueError(f'unsafe or unknown constraint syntax: {text}')
    return build(root)


def scalar(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, str):
        if not re.fullmatch(r'[A-Za-z0-9_./:+-]+', v):
            raise ValueError(f'invalid parameter value: {v!r}')
        if re.fullmatch(r'[+-]?\d+', v):
            return number(int(v))
        try:
            x = float(v)
        except ValueError:
            return v
        return number(x)
    return number(v)


def assignments(items):
    result = {}
    for item in items:
        key, sep, value = item.partition('=')
        if not sep or key in result:
            raise ValueError(f'invalid or duplicate assignment: {item}')
        result[key] = value
    return result


def spec(point):
    return ' '.join(f'{k}={point[k]}' for k in sorted(point))


def load_space(args):
    if args.space:
        data = json.loads(args.space.read_text())
        if not isinstance(data, dict) or not isinstance(data.get('constraints', []), list):
            raise ValueError('expected a space object with optional constraints list')
        params = data.get('params')
        rules = data.get('constraints', [])
    else:
        params = {k: v.split(',') for k, v in assignments(args.param).items()}
        rules = []
    if not isinstance(params, dict) or not params:
        raise ValueError('expected nonempty params object')
    axes = {}
    for key, values in sorted(params.items()):
        if not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', key) or not isinstance(values, list) or not values:
            raise ValueError(f'invalid parameter or empty axis: {key}')
        axes[key] = list(dict.fromkeys(map(scalar, values)))
    checks = [constraint(s, axes) for s in rules + args.constraint]

    def feasible(p):
        return all(check(p) for check in checks)

    fixed = {k: scalar(v) for k, v in assignments(args.base.split()).items()}
    if any(v not in axes.get(k, []) for k, v in fixed.items()):
        raise ValueError('base outside search space')
    initial = {k: [next(x for x in vs if x == fixed[k])] if k in fixed else vs
               for k, vs in axes.items()}
    base = next(filter(feasible, points(initial, 'grid', args.seed)), None)
    if base is None:
        raise ValueError('no feasible base')
    return axes, feasible, base


def shuffled_indices(n, rng):
    # Sparse Fisher-Yates: no Cartesian product allocation, even for n > sys.maxsize.
    swap = {}
    while n:
        i = rng.randrange(n)
        n -= 1
        value = swap.get(i, i)
        swap[i] = swap.get(n, n)
        swap.pop(n, None)
        yield value


def points(axes, strategy, seed):
    columns = list(axes.values())
    if strategy == 'grid':
        for row in itertools.product(*columns):
            yield dict(zip(axes, row))
        return
    rng = random.Random(seed)
    sizes = list(map(len, columns))
    period = 1
    radices = sizes
    if strategy == 'lhs':
        # Partition the product into diagonal cycles. Adding an axis of length d
        # splits each old cycle into gcd(period,d) distinct relative phases.
        # Each prefix therefore covers each level floor/ceil(n/d) times before
        # constraint filtering, with no duplicate tuples or rejection retries.
        radices = []
        columns = [list(c) for c in columns]
        for c in columns:
            rng.shuffle(c)
            radices.append(math.gcd(period, len(c)))
            period = math.lcm(period, len(c))
    for index in shuffled_indices(math.prod(radices), rng):
        phases = []
        for d in radices:
            index, phase = divmod(index, d)
            phases.append(phase)
        for step in range(period):
            yield {k: c[(phase + step) % len(c)]
                   for k, c, phase in zip(axes, columns, phases)}


def invoke(cmd, specs):
    argv = shlex.split(cmd)
    if not argv:
        raise ValueError('empty command')
    proc = subprocess.run(argv + specs, stdout=subprocess.PIPE, text=True, check=True)
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    if len(lines) < len(specs):
        raise ValueError(f'{cmd}: expected {len(specs)} JSON lines, got {len(lines)}')
    lines = lines[-len(specs):]
    for s, line in zip(specs, lines):
        obj = json.loads(line)
        if not isinstance(obj, dict) or type(obj.get('exact')) is not bool:
            raise ValueError(f'{cmd}: missing boolean exact for {s}')
        cases = obj.get('cases')
        row = dict(spec=s, exact=obj['exact'], cases={}, mean=None)
        if not obj['exact']:
            row['reason'] = 'inexact'
        elif not isinstance(cases, dict) or not cases:
            row['reason'] = 'missing cases'
        elif not all(type(x) in (float, int) and math.isfinite(x) for x in cases.values()):
            row['reason'] = 'invalid or non-finite score'
        else:
            row.update(cases=cases, mean=math.fsum(x / len(cases) for x in cases.values()))
        yield row


class Stage:
    def __init__(self, cmd, direction):
        self.cmd = cmd
        self.sign = 1 if direction == 'lower' else -1
        self.rows = {}
        self.keys = None

    def measure(self, specs, batch):
        for start in range(0, len(specs), batch):
            for row in invoke(self.cmd, specs[start:start + batch]):
                if row['mean'] is not None:
                    keys = row['cases'].keys()
                    if self.keys is None:
                        self.keys = keys
                    elif keys != self.keys:
                        raise ValueError('inconsistent case sets within stage')
                # The reference may also be a top-K spec. Keep the first
                # measurement, but never let a failed repeat qualify it.
                s = row['spec']
                if s not in self.rows or row['mean'] is None:
                    self.rows[s] = row

    def cost(self, s):
        mean = self.rows[s]['mean']
        return math.inf if mean is None else self.sign * mean

    def ranked(self):
        return sorted(self.rows, key=lambda s: (self.cost(s), s))

    def valid(self):
        return [s for s in self.ranked() if self.rows[s]['mean'] is not None]


def coordinate(args, axes, feasible, base, stage):
    current = base
    seen = {}
    for _ in range(args.rounds):
        before = current
        for key, levels in axes.items():
            trials = [current, *(dict(current, **{key: x}) for x in levels)]
            fresh = {}
            for point in trials:
                s = spec(point)
                if s not in seen and feasible(point):
                    fresh[s] = point
                    seen[s] = None
                    if len(seen) == args.max_configs:
                        break
            if not args.dry_run:
                stage.measure(list(fresh), args.screen_batch)
                # Cached neighbors may be better after a change on another axis.
                current = min((p for p in trials if spec(p) in seen),
                              key=lambda p: stage.cost(spec(p)))
            if len(seen) >= args.max_configs:
                return list(seen)
        if current == before:
            break
    return list(seen)


def dispatch(stage, baseline):
    table = {}
    rows = []
    valid = stage.valid()
    if baseline not in valid:
        raise ValueError('cannot emit dispatch without an exact finite baseline')
    for key, ref in stage.rows[baseline]['cases'].items():
        def cost(s):
            return stage.sign * stage.rows[s]['cases'][key], s != baseline, s
        best = min(valid, key=cost)
        value = stage.rows[best]['cases'][key]
        ratio = None
        if min(ref, value) > 0:
            ratio = ref / value if stage.sign == 1 else value / ref
            if not math.isfinite(ratio):
                ratio = None
        table[key] = dict(best_spec=best, value=value, base_value=ref, speedup=ratio)
        shape_key, m_val = key, 1
        if ':' in key:
            left, right = key.rsplit(':', 1)
            if right.isdigit():
                shape_key, m_val = left, int(right)
        for s in valid:
            v = stage.rows[s]['cases'][key]
            us = v if stage.sign == 1 else (1e6 / max(v, 1e-6))
            rows.append(dict(shape_key=shape_key, M=m_val, kernel_name=s, us=us))
    return dict(**table, rows=rows)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as f:
        try:
            json.dump(data, f, indent=2, allow_nan=False, sort_keys=True)
            f.write('\n')
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def enqueue(args, winners):
    why = f'sweep ({args.strategy})'
    if args.factory_bin:
        for s in winners:
            res = subprocess.run(
                [args.factory_bin, 'enqueue', str(args.enqueue_flow), '--why', why, '--', s],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                if res.returncode == 6 and 'duplicate' in (res.stderr or '').lower():
                    continue
                raise subprocess.CalledProcessError(res.returncode, res.args, res.stdout, res.stderr)
    elif winners:
        import hashlib
        args.enqueue_flow.mkdir(parents=True, exist_ok=True)
        qpath = args.enqueue_flow / 'ready.queue.jsonl'
        with (args.enqueue_flow / 'factory.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            existing = []
            if qpath.exists():
                for line in qpath.read_text(encoding='utf-8').splitlines():
                    if line.strip():
                        existing.append(json.loads(line))
            seen = {item.get('spec') for item in existing}
            now = time.time()
            for rank_idx, s in enumerate(winners):
                if s in seen:
                    continue
                seen.add(s)
                existing.append(dict(
                    id=hashlib.sha1(s.encode()).hexdigest()[:12],
                    spec=s,
                    priority=float(len(winners) - rank_idx),
                    predicted_gain=None,
                    engine=None,
                    why=why,
                    worker=os.environ.get('USER', 'sweep'),
                    created_at=now + rank_idx * 1e-4,
                    status='queued',
                ))
            with tempfile.NamedTemporaryFile(dir=args.enqueue_flow, mode='w', delete=False, encoding='utf-8') as f:
                try:
                    for item in existing:
                        f.write(json.dumps(item, sort_keys=True) + '\n')
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(f.name, qpath)
                finally:
                    Path(f.name).unlink(missing_ok=True)


def run(args):
    start = time.monotonic()
    axes, feasible, base = load_space(args)
    baseline = spec(base)
    screen = Stage(args.screen, args.direction)
    if args.strategy == 'coord':
        candidates = coordinate(args, axes, feasible, base, screen)
    else:
        stream = filter(feasible, points(axes, args.strategy, args.seed))
        candidates = list(map(spec, itertools.islice(stream, args.max_configs)))
    report = dict(strategy=args.strategy, seed=args.seed, direction=args.direction,
                  space_size=math.prod(map(len, axes.values())), base=baseline,
                  candidates=candidates, dry_run=args.dry_run)
    if args.dry_run:
        report['plan'] = dict(screen=args.screen, screen_batch=args.screen_batch,
                              score=args.score, top_k=args.top_k, rounds=args.rounds,
                              adaptive=args.strategy == 'coord', enqueue_flow=args.enqueue_flow,
                              factory_bin=args.factory_bin, emit_dispatch=args.emit_dispatch, out=args.out)
        return report
    if args.strategy != 'coord':
        screen.measure(candidates, args.screen_batch)
    top = screen.valid()[:args.top_k]
    final = screen
    winners = top
    if args.score and top:
        final = Stage(args.score, args.direction)
        final.measure([baseline, *top], len(top) + 1)
        if final.rows[baseline]['mean'] is None:
            raise ValueError('invalid score baseline')
        winners = [s for s in final.valid() if s in top]
    if args.emit_dispatch:
        if final is screen and baseline not in screen.rows:
            screen.measure([baseline], 1)
        save(args.emit_dispatch, dispatch(final, baseline))
    if args.enqueue_flow:
        enqueue(args, winners)
    ranked = final.valid()
    report.update(screened=[screen.rows[s] for s in screen.ranked()],
                  pruned_count=len(screen.rows) - len(screen.valid()), top_k=top,
                  scored=[] if final is screen else [final.rows[s] for s in final.ranked()],
                  survivors=winners, best_spec=ranked[0] if ranked else None,
                  elapsed_seconds=time.monotonic() - start)
    if args.out:
        save(args.out, report)
    return report


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--param', action='append', metavar='KEY=v1,v2')
    source.add_argument('--space', type=Path)
    p.add_argument('--constraint', action='append', default=[])
    p.add_argument('--strategy', choices=['grid', 'random', 'lhs', 'coord'], default='grid')
    p.add_argument('--base', default='')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-configs', type=positive, default=200)
    p.add_argument('--rounds', type=positive, default=3)
    p.add_argument('--screen')
    p.add_argument('--screen-batch', type=positive, default=16)
    p.add_argument('--direction', choices=['lower', 'higher'], default='lower')
    p.add_argument('--top-k', type=positive, default=6)
    p.add_argument('--score')
    p.add_argument('--enqueue-flow', type=Path)
    p.add_argument('--factory-bin')
    p.add_argument('--emit-dispatch', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    if not args.dry_run and not args.screen:
        p.error('--screen required unless --dry-run')
    if args.factory_bin and not args.enqueue_flow:
        p.error('--factory-bin requires --enqueue-flow')
    try:
        print(json.dumps(run(args), default=str, allow_nan=False, indent=2))
    except subprocess.CalledProcessError as e:
        if e.returncode == 75:  # climb.py temporary failure, not a bad candidate
            p.exit(75, f'{e}\n')
        p.error(str(e))
    except (OSError, ValueError, SyntaxError, ArithmeticError, TypeError) as e:
        p.error(str(e))


if __name__ == '__main__':
    main()
