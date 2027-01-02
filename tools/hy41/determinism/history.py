#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Reanalyze the historical raw controls and G replay. Emits no captured text."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys


def cases(results, pack):
    if pack == 'stock':
        records = [json.loads(s) for s in (results/'stock.log').read_text().splitlines()
                   if s.startswith('{"label"')][:21]
        if len(records) != 21 or [r['mode'] for r in records] != ['off'] * 14 + ['ram'] * 7:
            raise ValueError('incomplete stock replay')
        log = results/'262144-stock.server'
    else:
        records = [json.loads(s) for s in (results/'main.jsonl').read_text().splitlines()][:24]
        if len(records) != 24:
            raise ValueError('incomplete boundary control')
        log = results/'1048576-overlay.server'
    text = log.read_text()
    reader = re.findall(r'MEASURED PROMPT entry 0 case (ask-\w+): (\d+) tokens (through the prefill|in groups of rows).*?first token (\d+), value ([-.\d]+)', text)
    hashes = re.findall(r'BITS entry 0 case (ask-\w+): (\d+) best logits, hash ([0-9a-f]{16})', text)
    output = []
    for i, record in enumerate(records):
        name, size, path, first, value = reader[i]
        token_count = record['n'] if pack == 'stock' else record['usage']['prompt_tokens']
        if name != hashes[i][0] or int(size) != token_count:
            raise ValueError('server and client records disagree')
        if pack == 'overlay' and record['label'].split('-')[1:] != [size, str(i % 4)]:
            raise ValueError('boundary order')
        if pack == 'overlay' and i % 4 < 2 and (record['drafts_offered'] or record['reused_tokens']):
            raise ValueError('expected uncached raw boundary control')
        if pack == 'stock' and i < 14 and record['reused_tokens']:
            raise ValueError('unexpected stock reuse')
        output.append(dict(label=record['label'],n=token_count,path=path,first=first,value=value,
                           ids=record['sha'],values=int(hashes[i][1]),bits=hashes[i][2]))
    return output


def analyze(results):
    for pack in ('overlay','stock'):
        rows = cases(results, pack)
        for i in (range(0,24,4) if pack == 'overlay' else range(7)):
            a,b = rows[i],rows[i + (1 if pack == 'overlay' else 7)]
            if (a['n'],a['path'],a['values']) != (b['n'],b['path'],b['values']):
                raise ValueError('unmatched control')
            n = a['n']
            yield dict(pack=pack, control='raw/off' if pack == 'overlay' else 'draft/off',
                       label=a['label'], n=n, prefill=a['path']=='through the prefill',
                       far_padding=(-n)%64 if n>2048 else 0,
                       first_id_equal=a['first']==b['first'], ids_sha_equal=a['ids']==b['ids'],
                       logged_best_count=a['values'], cold_value=a['value'], warm_value=b['value'],
                       cold_hash=a['bits'], warm_hash=b['bits'], hash_equal=a['bits']==b['bits'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    rows = list(analyze(parser.parse_args().results))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
