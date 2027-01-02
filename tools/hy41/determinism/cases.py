#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate replay inputs in memory and emit only identity/sequence metadata.

No server is opened or contacted. A supervised test driver can iterate the
same requests. A different process key requires a clean engine load.
"""
import argparse
import copy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import random
import struct
import sys


@dataclass(frozen=True)
class Case:
    process: str
    label: str
    prompt: tuple
    drafts: bool = False
    cache: str = 'off'
    budget: int = 12
    session: str = ''
    expected_miss: bool = False

    def request(self):
        result = dict(prompt=list(self.prompt), drafts=self.drafts, max_tokens=self.budget,
                      prefix_cache=self.cache, return_token_ids=True)
        if self.session:
            result['cache_session'] = self.session
        return result

    def identity(self):
        digest,tag = fingerprint(self.prompt)
        return dict(process=self.process, label=self.label, prompt=len(self.prompt), sha256=digest,
                    input=tag, drafts=self.drafts, cache=self.cache, budget=self.budget,
                    session=self.session, expected_miss=self.expected_miss)


@lru_cache(maxsize=256)
def fingerprint(ids):
    raw = struct.pack(f'<{len(ids)}I', *ids)
    h = 14695981039346656037
    for byte in raw:
        h = (h ^ byte) * 1099511628211 & ((1 << 64)-1)
    return hashlib.sha256(raw).hexdigest(),f'{h:016x}'


def boundary(n,seed=None):
    if seed is None:
        pattern = (44,13,22,17,46,16,92,881,219,65)
        return (pattern*((n+9)//10))[:n]
    rng = random.Random(seed)
    return tuple(rng.randrange(16, 1100) for _ in range(n))


def raw_cases():
    # Reproduce the original order, including its 2048 -> 2049 predecessor.
    for n in (128,2047,2048,2049,2633,3497):
        for j,(d,c) in enumerate(((False,'off'),(False,'off'),(True,'off'),(True,'live'))):
            yield Case('historical',f'boundary-{n}-{j}',boundary(n),d,c)
    for n in (2633,3497):
        target = boundary(n)
        for i in range(2):
            p = f'cold-{n}-{i}'
            yield Case(p,'cold',target)
            yield Case(p,'warm-1',target)
            yield Case(p,'warm-2',target)
        for kind,before in (('shorter',n-128),('same',n),('longer',n+128)):
            for seed in (1229,131,271):
                p = f'{kind}-{n}-{seed}'
                other = boundary(before,seed)
                yield Case(p,'unrelated',other)
                yield Case(p,'target',target)
                yield Case(p,'warm',target)
                yield Case(p,'draft',target,True)
                yield Case(p,'ram-forced-miss',target,False,'ram',12,'fresh',True)
    # Include every residue around the pool, both reader widths, the final
    # mirrored pool, the first striped pools and the next rank-0 stripe.
    edges = (4,64,128,512,2048,2052,2112,2176,190464,190468,190472,190476)
    for n in sorted({k+i for k in edges for i in (-1,0,1,2)}):
        p = 'stripe' if n >= 190463 else 'edges'
        yield Case(p,f'off-{n}',boundary(n))
        yield Case(p,f'repeat-{n}',boundary(n))


def module(file):
    spec = spec_from_file_location(file.stem,file)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def g_cases(project,installed):
    """Match the original G sessions' pre-rendered IDs without logging text.

    The legacy adapter has no group-aware 'multi' path. Keep the two branch
    comparisons classified as isolated live/forced RAM misses in that adapter.
    """
    adapter = module(Path(__file__).resolve().parents[1]/'hy41_text.py')
    original = module(installed/'hy41_text.py')
    client = module(project/'spg/src/tests/hy41_sprint/session_client.py')
    cwd = Path.cwd()
    try:
        os.chdir(project/'spg/src')
        streams = []
        for label in ('A','B'):
            path, = (project/'sprint-1227b/sessions').glob(f'*-{label}.jsonl')
            streams.append(client.turns(path))
    finally:
        os.chdir(cwd)
    a,b = streams
    edit = copy.deepcopy(a[2])
    edit[-1]['content'] = 'edited: ' + edit[-1]['content']
    turns = [('A0',a[0],1342), ('B0',b[0],1405), ('A1',a[1],2633), ('B1',b[1],2696),
             ('A2',a[2],3497), ('rewind',a[0],1342), ('edit',edit,3499),
             ('isolated',a[2],3497), ('branch',a[2],3497)]
    old_chat, new_chat = original.Chat(), adapter.Chat()
    old_tok = original.Tokenizer()
    new_tok = adapter.Tokenizer(str(installed/'tokenizer.json'))
    rendered = []
    for label,m,n in turns:
        old = old_chat.render(m,client.TOOLS,'high')
        new = new_chat.render(m,client.TOOLS,'high')
        ids = tuple(new_tok.encode(new))
        if old != new or tuple(old_tok.encode(old)) != ids or len(ids) != n:
            raise ValueError(f'G {label} failed pinned rendering or length')
        rendered.append((label,ids))
    for draft in (False,True):
        for rev in (False,True):
            process = f'G-draft{int(draft)}-rev{int(rev)}'
            for mode in ('off1','off2','forced','live','ram'):
                cache = 'off' if mode.startswith('off') else 'ram' if mode == 'forced' else mode
                for label,ids in rendered[::-1] if rev else rendered:
                    if cache == 'off':
                        session = ''
                    elif mode == 'forced':
                        session = 'miss-' + label
                    elif label in ('isolated','branch'):
                        session = label
                    else:
                        session = 'B' if label.startswith('B') else 'A'
                    yield Case(process,mode+'-'+label,ids,draft,cache,8,session,
                               mode == 'forced' or label in ('isolated','branch'))


def cases(project,installed):
    yield from raw_cases()
    yield from g_cases(project,installed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('installed',type=Path)
    parser.add_argument('--process')
    args = parser.parse_args()
    seen = set()
    for case in cases(args.project.resolve(),args.installed.resolve()):
        if args.process and case.process != args.process:
            continue
        key = (case.process,case.label)
        if key in seen or len(case.prompt)+case.budget > 262144:
            raise ValueError(f'invalid case {key}')
        seen.add(key)
        print(json.dumps(case.identity(),sort_keys=True))
    if not seen:
        parser.error('unknown process')


if __name__ == '__main__':
    main()
