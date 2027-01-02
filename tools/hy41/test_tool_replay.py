#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare installed and candidate HY41 tool parsers on CPU. No tools run."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import hy41_text
from test_tool_integrity import READ, call, read, wrap


def cases(tok):
    for text in ('a', 'héllo🙂', 'a\nb', '{"nested":[1,2]}', '0012', '', ' '):
        for count in (1, 2):
            yield 'ordinary', tok.encode(wrap(read(text) * count)), [{'path': text}] * count
    invalid = [wrap(call('write', ('path', 'x'))), wrap(call('read', ('other', 'x'))),
               wrap(call('read')), wrap(call('read', ('path', 'x'), ('path', 'y'))),
               wrap(read('x'))[:-3]]
    special = hy41_text.Parser(tok, False, [READ]).ids
    invalid.extend(wrap(read('before' + tok.names[i] + 'after')) for i in special)
    for text in invalid:
        yield 'malformed', tok.encode(text), None
    left, right = wrap(read('VALUE')).split('VALUE')
    a, b = tok.encode(left), tok.encode(right)
    for token in tok.names:
        yield 'special_id', a + [token] + b, None
        yield 'literal_bytes', a + tok.encode(tok.names[token], special=False) + b, None
    tokens = tok.encode(wrap(read('a'), read('b')))
    for cut in range(1, len(tokens)):
        yield 'truncated_pair', tokens[:cut], None


def replay(module, tok, feed):
    result = {}
    t0 = time.process_time_ns()
    policy = module.ToolPolicy([READ]) if hasattr(module, 'ToolPolicy') else [READ]
    for label, ids, expected in feed:
        parser = module.Parser(tok, False, policy)
        row = result.setdefault(label, Counter())
        row['cases'] += 1
        calls = []
        try:
            for t in ids:
                calls.extend(v for k, v in parser.feed(t) if k == 'tool')
            if calls:
                row['early_delivery'] += 1
            calls.extend(v for k, v in parser.end() if k == 'tool')
        except ValueError:
            row['typed_rejections'] += 1
        if expected is not None:
            if [json.loads(c['function']['arguments']) for c in calls] == expected:
                row['correct'] += 1
        elif calls:
            row['malformed_delivery'] += 1
    return {'cpu_ns': time.process_time_ns() - t0, 'classes': result}


def main():
    parser = ArgumentParser()
    parser.add_argument('--control-dir', required=True, type=Path, help='trusted installed HY41 pack')
    args = parser.parse_args()
    control = args.control_dir / 'hy41_text.py'
    spec = importlib.util.spec_from_file_location('installed_hy41_text', control)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    tok = hy41_text.Tokenizer(args.control_dir / 'tokenizer.json')
    feed = list(cases(tok))
    for label, module in (('installed', old), ('candidate', hy41_text)):
        data = replay(module, tok, feed)
        print(json.dumps({'arm': label, 'scope': 'CPU parser only',
                          'sha256': hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                          **data}), flush=True)
    for kind, row in data['classes'].items():
        expected = 'correct' if kind == 'ordinary' else 'typed_rejections'
        if row[expected] != row['cases'] or row['early_delivery'] or row['malformed_delivery']:
            raise RuntimeError(f'tool integrity gate failed for {kind}')


if __name__ == '__main__':
    main()
