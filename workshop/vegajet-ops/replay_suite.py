#!/usr/bin/env python3
"""English replay scorecard. No engine or device access except via an explicit runner.

Runner protocol: CMD receives positional arm specs and one JSON plan on stdin.
VJ_REPLAY_CORPUS is the corpus directory; VJ_REPLAY_ARMS is a JSON array.
Emit JSONL (or a JSON array) of arm, case_id, ttft_ms, decode_tok_s, wall_s,
thermal_pause_s, tokens_out, exact, M, N. Times are per case, tokens are total
across chats. wall_s already includes reported pauses. --thermal-pause-s adds
an unreported pause per case for sensitivity analysis. Dry runs never score.

Regime scores are weighted means of case rates; combined weights regimes
equally. Effective throughput pools actual tokens and elapsed seconds.
Dispatch uses shape_key '<regime>:N=<concurrency>' and latency in us/token.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tempfile

REGIMES = ('single', 'swarm')
DEFAULT_DIR = '/srv/dev-bulk/replays'
SYSTEM = 'System: You maintain a Python job scheduler. Use repository tools and cite test evidence.\n'


def seeds():
    single = [
        ('edit', 2048, 'scheduler', 256, SYSTEM +
         'User: Edit retry_delay(attempt) so it returns min(60, 2 ** attempt) seconds without constructing huge powers. Reject negative attempts and add boundary tests.'),
        ('tools', 8192, 'scheduler', 768, SYSTEM +
         'User: Find why a cancelled job runs again.\nAssistant: search("requeue")\nTool: worker.py:72 finally: queue.requeue(job)\nAssistant: read("queue.py", 40, 50)\nTool: requeue checks only job.attempts < limit.\nUser: Choose the next tool call, then propose a race-safe fix and a regression test.'),
        ('repo', 65536, 'storage', 2048,
         'Review the attached repository snapshot, including the migration history, snapshot reader and compactor. Trace a write across a crash during compaction. Identify ordering assumptions and give a staged migration with rollback checks. Separate evidence from hypotheses.'),
        ('extract', 4096, 'tickets', 192,
         'Return only a JSON array with ticket, owner, due_date and blocked fields. On 2026-03-02 Sam accepted T42 for March 9; T43 is blocked by T42 and has no owner or deadline. Use ISO dates and null for missing values.'),
        ('trace', 16384, 'async', 768,
         'Diagnose this failure seen only on shutdown: worker.py:49 await client.flush() -> pool.py:91 loop.create_task(send()) -> RuntimeError: Event loop is closed. The finalizer runs after asyncio.run returns. Explain the ownership error and show a minimal fix that drains pending writes.'),
        ('prose', 4096, 'public', 512,
         'Write a plain English notice for library patrons about a two-week elevator repair starting June 3. Explain how to request curbside pickup or accessible meeting space. Keep the tone warm and do not invent contact details.')]
    swarm = [
        ('review', 10, 32768, .8, 1024,
         'Share the repository and patch across ten reviewers. Assign each a different changed module. Report the highest impact regression with a line reference and a failing test, or state why the module is safe.'),
        ('burst', 16, 8192, .25, 384,
         'Start sixteen invoice extractions together, one distinct vendor packet per agent. Return invoice number, currency, tax and total as JSON. Flag inconsistent sums rather than guessing.'),
        ('diverge', 24, 16384, .1, 1536,
         'Investigate twenty-four different build incidents in parallel. Each agent chooses its own search, log inspection and test calls based on the previous tool response. Cover compiler, packaging, database and network failures. Return evidence and a fix.'),
        ('sustain', 30, 32768, .2, 4096,
         'Maintain thirty independent support chats throughout the thermal observation window. Alternate detailed troubleshooting, follow-up questions and handoff summaries. Refill completed chats immediately and preserve each active conversation.')]
    for key, ctx, group, limit, prompt in single:
        yield dict(id=key, regime='single', concurrency=1, target_ctx=ctx,
                   prefix_group=group, max_tokens=limit, prompt=prompt, weight=1)
    for key, n, ctx, ratio, limit, prompt in swarm:
        yield dict(id=key, regime='swarm', concurrency=n, target_ctx=ctx,
                   shared_prefix_ratio=ratio, max_tokens=limit, prompt=prompt, weight=1)


def dump(obj):
    return json.dumps(obj, allow_nan=False, separators=(',', ':'))


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w', encoding='utf8') as f:
        try:
            f.write(text)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def lines(rows):
    return ''.join(dump(row) + '\n' for row in rows)


def records(stream):
    for i, line in enumerate(stream, 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'expected object on line {i}')
            yield row


def number(x, name, *, positive=False, integer=False):
    if (type(x) not in (int, float) or not math.isfinite(x) or x < 0
            or (positive and not x) or (integer and type(x) is not int)):
        raise ValueError(f'invalid {name}')
    return x


def count(x, name):
    return number(x, name, positive=True, integer=True)


def label(x):
    if not isinstance(x, str) or not x.strip() or not x.isprintable():
        raise ValueError('invalid identifier')
    return x


def corpus_path(directory, regime):
    return directory / f'real_{regime}.jsonl'


def initialize(a):
    for regime in REGIMES:
        path = corpus_path(a.dir, regime)
        if a.force or not path.exists():
            save(path, lines(r for r in seeds() if r['regime'] == regime))


def synthetic(size, seed):
    """Use only generated language, never regex-redacted source substrings."""
    rng = random.Random(seed)
    parts = []
    while size > 0:
        verb = rng.choice(('Review', 'Describe', 'Compare', 'Check', 'Explain', 'Summarize'))
        item = rng.choice(('test report', 'release plan', 'issue history', 'patch', 'job queue'))
        action = rng.choice(('list risks', 'suggest fixes', 'cite evidence', 'identify gaps'))
        sentence = f'{verb} the {item} and {action}. '
        parts.append(sentence[:size])
        size -= len(sentence)
    return ''.join(parts)


def content(msg):
    if not isinstance(msg, dict):
        raise ValueError('expected chat message')
    text = msg.get('content') or ''
    if isinstance(text, list):
        text = ''.join(p.get('text', '') for p in text if isinstance(p, dict))
    if not isinstance(text, str):
        raise ValueError('expected text')
    return text + (dump(msg['tool_calls']) if msg.get('tool_calls') else '')


def harvest(a):
    if a.input_log.resolve() == a.out.resolve():
        raise ValueError('output would replace input log')
    salt = os.urandom(32)
    rows = []
    count(a.max_items, 'max-items')
    with a.input_log.open(encoding='utf8') as source:
        for log in records(source):
            req = log.get('request', log.get('body', log))
            if not isinstance(req, dict):
                raise ValueError('expected request object')
            msgs = req.get('messages') or []
            if msgs:
                texts = [content(m) for m in msgs]
                prompt = '\n'.join(texts)
                if msgs[0].get('role') in ('system', 'developer') or len(msgs) > 1:
                    prefix = texts[0]
                else:
                    prefix = prompt.partition('\n')[0][:128]
            else:
                prompt = req.get('prompt', '')
                if not isinstance(prompt, str):
                    raise ValueError('expected text prompt')
                prefix = prompt.partition('\n')[0] if '\n' in prompt else prompt[:128]
            if not prompt.strip():
                continue
            group = hashlib.blake2s(prefix.encode(), key=salt, digest_size=12).hexdigest()
            usage = log.get('usage') or {}
            limit = (req.get('max_completion_tokens') or req.get('max_tokens') or
                     usage.get('completion_tokens') or 512)
            ctx = req.get('target_ctx') or usage.get('prompt_tokens') or (len(prompt) + 3) // 4
            row = dict(id=f'log-{len(rows)+1:05}', regime=a.regime, concurrency=1,
                       target_ctx=count(ctx, 'target_ctx'), prefix_group=group,
                       max_tokens=count(limit, 'max_tokens'), weight=1,
                       prompt=synthetic(len(prefix), group) + synthetic(len(prompt)-len(prefix), os.urandom(16)))
            if 'completion_tokens' in usage:
                row['tokens_out'] = number(usage['completion_tokens'], 'completion_tokens', integer=True)
            if a.regime == 'swarm':
                # OpenAI n counts completions, not simultaneous clients.
                n = next((d[k] for d in (req, log) for k in ('concurrency', 'N') if k in d), 10)
                if count(n, 'concurrency') == 1:
                    raise ValueError('swarm requires concurrency greater than one')
                row['concurrency'] = n
                ratio = req.get('shared_prefix_ratio', log.get('shared_prefix_ratio', len(prefix) / len(prompt)))
                if number(ratio, 'shared_prefix_ratio') > 1:
                    raise ValueError('prefix ratio exceeds one')
                row['shared_prefix_ratio'] = ratio
            rows.append(row)
            if len(rows) == a.max_items:
                break
    if not rows:
        raise ValueError('no text requests')
    save(a.out, lines(rows))


def load_cases(directory, profile, single_corpus=None, swarm_corpus=None, swarm_concurrency=None):
    cases = {}
    for regime in REGIMES if profile == 'both' else (profile,):
        if regime == 'single' and single_corpus:
            cpath = Path(single_corpus)
        elif regime == 'swarm' and swarm_corpus:
            cpath = Path(swarm_corpus)
        else:
            cpath = corpus_path(directory, regime)
        with cpath.open(encoding='utf8') as source:
            rows = list(records(source))
        if not rows:
            raise ValueError(f'empty {regime} corpus')
        for row in rows:
            row = dict(row)
            if regime == 'swarm' and swarm_concurrency is not None:
                row['concurrency'] = count(swarm_concurrency, 'swarm-concurrency')
            key = regime + ':' + label(row['id'])
            n = count(row['concurrency'], 'concurrency')
            if key in cases or row['regime'] != regime or (n == 1) != (regime == 'single'):
                raise ValueError(f'duplicate or inconsistent case {key}')
            number(row['weight'], 'weight', positive=True)
            count(row['target_ctx'], 'target_ctx')
            count(row['max_tokens'], 'max_tokens')
            if not isinstance(row['prompt'], str) or not row['prompt'].strip():
                raise ValueError(f'empty prompt for {key}')
            cases[key] = row
    return cases


def runner_rows(text):
    if text.lstrip().startswith('['):
        yield from json.loads(text)
    else:
        for obj in records(text.splitlines()):
            if 'metrics' in obj:
                for r in obj['metrics']:
                    if not isinstance(r, dict):
                        raise ValueError('expected metric object')
                    if 'arm' in obj and r.get('arm', obj['arm']) != obj['arm']:
                        raise ValueError('conflicting arm labels')
                    yield dict(r, arm=obj.get('arm', r.get('arm')))
            else:
                yield obj


def measure(raw, cases, extra):
    cid = label(raw.get('case_id', raw.get('id')))
    if cid not in cases:
        matches = [k for k, c in cases.items() if c['id'] == cid and raw.get('regime', c['regime']) == c['regime']]
        if len(matches) != 1:
            raise ValueError(f'unknown or ambiguous case {cid}')
        cid = matches[0]
    c = cases[cid]
    if (raw.get('regime', c['regime']) != c['regime'] or count(raw['N'], 'N') != c['concurrency']
            or type(raw['exact']) is not bool):
        raise ValueError(f'inconsistent N, regime or exact for {cid}')
    wall = number(raw['wall_s'], 'wall_s')
    pause = number(raw['thermal_pause_s'], 'thermal_pause_s')
    if pause > wall:
        raise ValueError('thermal pause exceeds inclusive wall time')
    tokens = number(raw['tokens_out'], 'tokens_out', integer=True)
    return dict(case_id=cid, regime=c['regime'], weight=c['weight'], N=raw['N'],
                M=count(raw['M'], 'M'), exact=raw['exact'], tokens_out=tokens,
                ttft_ms=number(raw['ttft_ms'], 'ttft_ms'), decode_tok_s=number(raw['decode_tok_s'], 'decode_tok_s'),
                wall_s=wall + extra, thermal_pause_s=pause + extra,
                effective_tok_s=tokens / max(wall + extra, 1e-6))


def weighted(rows):
    return (sum(r['weight'] * r['effective_tok_s'] for r in rows) /
            sum(r['weight'] for r in rows))


def score_rates(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['regime']].append(r)
    rates = {k: weighted(v) for k, v in groups.items()}
    return rates, sum(rates.values()) / len(rates)


def summarize(arm, rows):
    rates, combined = score_rates(rows)
    return dict(arm=arm, cases={r['case_id']: r['effective_tok_s'] for r in rows},
                exact=all(r['exact'] for r in rows), regimes=rates,
                single_score=rates.get('single'), swarm_score=rates.get('swarm'),
                combined_score=combined,
                effective_tok_s=sum(r['tokens_out'] for r in rows) / max(sum(r['wall_s'] for r in rows), 1e-6),
                thermal_pause_s=sum(r['thermal_pause_s'] for r in rows))


def score(a):
    arms = [label(s) for s in a.arm + a.specs]
    if not arms:
        raise ValueError('provide at least one arm spec')
    extra = number(a.thermal_pause_s, 'thermal-pause-s')
    cases = load_cases(
        a.corpus_dir,
        a.profile,
        single_corpus=getattr(a, 'single_corpus', None),
        swarm_corpus=getattr(a, 'swarm_corpus', None),
        swarm_concurrency=getattr(a, 'swarm_concurrency', None),
    )
    cmd = shlex.split(a.runner) if a.runner else []
    env = dict(VJ_REPLAY_ENGINE=a.engine, VJ_REPLAY_PROFILE=a.profile,
               VJ_REPLAY_CORPUS=str(a.corpus_dir.resolve()), VJ_REPLAY_ARMS=dump(arms))
    plan = dict(engine=a.engine, profile=a.profile, arms=arms, loads=1, env=env,
                argv=cmd + arms if cmd else None, cases=[dict(c, case_id=k) for k, c in cases.items()],
                additional_pause_s=extra)
    if a.dry_run:
        if a.out:
            save(a.out, dump(plan) + '\n')
        print(dump(plan))
        return 0
    if not cmd:
        raise ValueError('score requires --runner or --dry-run')
    proc = subprocess.run(plan['argv'], input=dump(plan) + '\n', env={**os.environ, **env},
                          stdout=subprocess.PIPE, encoding='utf8')
    if proc.returncode:
        return proc.returncode if proc.returncode > 0 else 1
    slots = [{} for _ in arms]
    for raw in runner_rows(proc.stdout):
        if not isinstance(raw, dict):
            raise ValueError('expected metric object')
        arm = label(raw['arm'])
        row = measure(raw, cases, extra)
        key = row['case_id']
        if 'arm_index' in raw:
            idx = int(raw['arm_index'])
            if idx < 0 or idx >= len(arms) or arms[idx] != arm or key in slots[idx]:
                raise ValueError(f'unexpected or duplicate result {arm}/{key}')
            slots[idx][key] = row
        else:
            target = next((i for i, a_name in enumerate(arms) if a_name == arm and key not in slots[i]), None)
            if target is None:
                raise ValueError(f'unexpected or duplicate result {arm}/{key}')
            slots[target][key] = row
    summaries, results = [], []
    for arm, found in zip(arms, slots):
        if found.keys() != cases.keys():
            raise ValueError(f'missing cases for {arm}: {sorted(cases.keys() - found.keys())}')
        rows = [found[k] for k in cases]
        summary = summarize(arm, rows)
        summaries.append(summary)
        results.append(dict(summary, engine=a.engine, metrics=rows))
    output = lines(summaries)
    if a.out:
        save(a.out, lines(results))
    print(output, end='')
    return 0


def dispatch_rows(path):
    """Require equal case coverage and exactness throughout each candidate bucket."""
    buckets = defaultdict(lambda: defaultdict(list))
    engines = set()
    with path.open(encoding='utf8') as source:
        for obj in records(source):
            if 'engine' in obj:
                engines.add(label(obj['engine']))
            arm = label(obj['arm'])
            for row in obj.get('metrics', [obj]):
                regime = row['regime']
                m, n = count(row['M'], 'M'), count(row['N'], 'N')
                if regime not in REGIMES or (regime == 'single') != (n == 1) or m > 2147483647:
                    raise ValueError('invalid dispatch bucket')
                if type(row['exact']) is not bool:
                    raise ValueError('expected boolean exact')
                if 'tokens_out' in row and 'wall_s' in row:
                    rate = number(row['tokens_out'], 'tokens_out', integer=True) / max(number(row['wall_s'], 'wall_s'), 1e-6)
                else:
                    rate = number(row['effective_tok_s'], 'effective_tok_s')
                buckets[regime, m, n][arm].append(dict(regime=regime,
                    case_id=label(row.get('case_id', row.get('id', 'default'))),
                    weight=number(row.get('weight', 1), 'weight', positive=True),
                    exact=row['exact'], effective_tok_s=rate))
    if len(engines) > 1:
        raise ValueError('do not mix engines in a dispatch table')
    if not buckets:
        raise ValueError('no measurements')
    return buckets


def pareto(a):
    # Use the installed gate in the staging directory too, without copying its schema.
    if not Path(__file__).with_name('dispatch_gate.py').is_file():
        sys.path.insert(0, '/srv/dev/projects/vegajet-ops')
    import dispatch_gate

    measurements, info = [], {}
    for (regime, m, n), candidates in sorted(dispatch_rows(a.results).items()):
        shape = f'{regime}:N={n}'
        coverage = {(r['case_id'], r['weight']) for rows in candidates.values() for r in rows}
        eligible = {}
        for arm, rows in candidates.items():
            if not all(r['exact'] for r in rows):
                continue
            # Repeated runs should not give a task extra influence.
            repeats = defaultdict(list)
            for r in rows:
                repeats[r['case_id'], r['weight']].append(r)
            if repeats.keys() != coverage:
                continue
            merged = [dict(group[0], effective_tok_s=weighted(group)) for group in repeats.values()]
            speed = weighted(merged)
            if speed > 0:
                eligible[arm] = merged
                measurements.append((shape, m, arm, 1e6 / speed))
        if not eligible:
            raise ValueError(f'no complete exact positive-rate arm for {shape} M={m}')
        info[shape, m] = regime, n, eligible
    table = dispatch_gate.build_dispatch_table(measurements)
    print('regime    M    N  winner                  tok/s   vs base')
    best, base = [], []
    for entry in table['entries']:
        m, arm = entry['M'], entry['kernel']
        regime, n, eligible = info[entry['shape_key'], m]
        speed = weighted(eligible[arm])
        best.extend(eligible[arm])
        gain = 'n/a'
        if 'base' in eligible:
            base.extend(eligible['base'])
            gain = f"{speed / weighted(eligible['base']):.3f}x"
        entry.update(regime=regime, N=n, effective_tok_s=speed)
        print(f'{regime:7} {m:3} {n:4}  {arm:20} {speed:9.2f} {gain:>9}')
    gain = None
    if len(base) == len(best):
        gain = score_rates(best)[1] / score_rates(base)[1]
    table['combined_speedup_vs_base'] = gain
    print('Combined auto-dispatch vs base:', 'n/a' if gain is None else f'{gain:.3f}x')
    if a.out:
        save(a.out, dispatch_gate.export_json(table) + '\n')
    if a.header_out:
        save(a.header_out, dispatch_gate.export_cpp_header(table))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    default = os.environ.get('VJ_REPLAY_DIR') or DEFAULT_DIR
    init = commands.add_parser('init-corpus')
    init.add_argument('--dir', type=Path, default=default)
    init.add_argument('--force', action='store_true')
    init.set_defaults(func=initialize)
    take = commands.add_parser('harvest', help='replace request text with length-matched synthetic English')
    take.add_argument('input_log', type=Path)
    take.add_argument('--out', type=Path, required=True)
    take.add_argument('--regime', choices=REGIMES, required=True)
    take.add_argument('--max-items', type=int, default=50)
    take.set_defaults(func=harvest)
    run = commands.add_parser('score')
    run.add_argument('engine')
    run.add_argument('--profile', choices=(*REGIMES, 'both'), required=True)
    run.add_argument('--arm', action='append', default=[])
    run.add_argument('specs', nargs='*', help='positional arms appended by climb.py')
    run.add_argument('--corpus-dir', '--dir', type=Path, default=default)
    run.add_argument('--single-corpus', type=Path, help='Override path to single-user replay JSONL')
    run.add_argument('--swarm-corpus', type=Path, help='Override path to swarm replay JSONL')
    run.add_argument('--swarm-concurrency', type=int, help='Override swarm concurrency N')
    run.add_argument('--runner')
    run.add_argument('--thermal-pause-s', type=float, default=0, help='additional unreported seconds per case')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--out', type=Path)
    run.set_defaults(func=score)
    pick = commands.add_parser('pareto')
    pick.add_argument('results', type=Path)
    pick.add_argument('--out', type=Path)
    pick.add_argument('--header-out', type=Path)
    pick.set_defaults(func=pareto)
    args, tail = parser.parse_known_args(argv)
    if tail:
        if args.func != score or any(arg.startswith('-') for arg in tail):
            parser.error('unexpected arguments: ' + ' '.join(tail))
        args.specs.extend(tail)
    try:
        return args.func(args)
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main())
