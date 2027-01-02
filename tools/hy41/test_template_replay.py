#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""T04 CPU replay. Run with --project HY41_FLASH --tokenizer TOKENIZER.
Only aggregate timings, counts, prompt IDs and digests leave the replay.
"""
from argparse import ArgumentParser
from array import array
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

from hy41_text import Chat, TemplateTokenCache, Tokenizer


def recover(root):
    # The existing private replay helper reads AGENTS.md relative to spg/src.
    prev = Path.cwd()
    try:
        os.chdir(root / 'spg/src')
        sys.path.insert(0, str(Path.cwd() / 'tests/hy41_sprint'))
        from session_client import turns, TOOLS
        sessions = root / 'sprint-1227b/sessions'
        groups = [turns(next(sessions.glob('*-' + lane + '.jsonl')), 8) for lane in 'ABCD']
        return {(lane, n): turn for lane, group in enumerate(groups) for n, turn in enumerate(group)}, TOOLS
    finally:
        os.chdir(prev)
        sys.path.pop(0)


def digest(ids):
    raw = array('I', ids)
    if sys.byteorder != 'little':
        raw.byteswap()
    return sha256(raw.tobytes()).hexdigest()


def replay(chat, tok, turns, tools, reference, order, enabled):
    cache = TemplateTokenCache(tok)
    tickets = {}
    reused = count = hits = render_ns = encode_ns = cpu_ns = 0
    for i in order:
        lane = i[0]
        cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        text = chat.render(turns[i], tools, 'high')
        mid = time.perf_counter_ns()
        if enabled:
            ids, tickets[lane], n = cache.encode(text, chat.identity, tools, tickets.get(lane))
        else:
            ids = tok.encode(text)
            n = 0
        stop = time.perf_counter_ns()
        cpu_ns += time.process_time_ns() - cpu
        render_ns += mid - start
        encode_ns += stop - mid
        if ids != reference[i]:
            raise RuntimeError(f'T04 ID mismatch at {i}')
        count += len(ids)
        reused += n
        hits += bool(n)
    if enabled and hits != len(order) - len(tickets):
        raise RuntimeError('unexpected hit count')
    return dict(cache=enabled, ids=count, reused=reused, hits=hits, payload_bytes=cache.bytes,
                encode_ns=encode_ns, render_ns=render_ns, total_ns=encode_ns + render_ns, cpu_ns=cpu_ns)


def bootstrap(ratios, rng):
    n = len(ratios)
    samples = sorted(statistics.median(rng.choices(ratios, k=n)) for _ in range(10000))
    return dict(median=statistics.median(ratios), interval95=[samples[249], samples[9749]])


def main():
    parser = ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--control-dir', type=Path, help='trusted installed HY41 pack for independent token comparison')
    parser.add_argument('--blocks', type=int, default=5)
    parser.add_argument('--seed', type=int, default=1229)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    turns, tools = recover(args.project.resolve())
    tok = Tokenizer(args.tokenizer)
    chat = Chat(tokenizer=tok)
    print(json.dumps(dict(scope='CPU only, tokenizer and rendering, private tickets per lane',
                          endpoint='total_ns control/candidate', blocks=args.blocks, seed=args.seed,
                          template=chat.identity.hex(), tokenizer=sha256(args.tokenizer.read_bytes()).hexdigest())),
          flush=True)
    t0 = time.perf_counter_ns()
    reference = {key: tok.encode(chat.render(body, tools, 'high')) for key, body in turns.items()}
    cold = time.perf_counter_ns() - t0
    print(json.dumps(dict(cold_full_ns=cold, ids=sum(map(len, reference.values())),
                          references={f'{lane}:{n}': digest(ids) for (lane, n), ids in reference.items()})),
          flush=True)
    if args.control_dir:
        path = args.control_dir / 'hy41_text.py'
        spec = importlib.util.spec_from_file_location('installed_hy41_text', path)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        old_chat, old_tok = baseline.Chat(), baseline.Tokenizer()
        for key, body in turns.items():
            text = old_chat.render(body, tools, 'high')
            if text != chat.render(body, tools, 'high') or old_tok.encode(text) != reference[key]:
                raise RuntimeError(f'installed template or ID mismatch at {key}')
        print(json.dumps(dict(control_sha256=sha256(path.read_bytes()).hexdigest(),
                              installed_exact=len(reference), installed_ids=sum(map(len, reference.values())))),
              flush=True)
        del old_tok, old_chat
    for clients in (1, 2, 4):
        ratios = {'total_ns': [], 'encode_ns': []}
        for block in range(args.blocks):
            order = [(lane, n) for n in range(8) for lane in rng.sample(range(clients), clients)]
            first = block % 2 == 1
            rows = [replay(chat, tok, turns, tools, reference, order, enabled)
                    for enabled in (first, not first, first)]
            for metric, series in ratios.items():
                a, b, c = [row[metric] for row in rows]
                ratio = (a + c) / (2 * b)
                series.append(1 / ratio if first else ratio)
            print(json.dumps(dict(clients=clients, block=block, order=order, rows=rows)), flush=True)
        print(json.dumps(dict(clients=clients, exact=True, ratios=ratios,
                              stats={metric: bootstrap(series, rng) for metric, series in ratios.items()})), flush=True)


if __name__ == '__main__':
    main()
