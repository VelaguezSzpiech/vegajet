#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay prior target records without reclassifying the old hosts as serving."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import ledger

PINS = {
    'serialfour1a': '52ffd8855c61ee0bf1ca72d74743cf186f34f12aa1fe2330492b619dba4a6ad6',
    'slots2a1': '6172c9ed0ccfa5240860cafb0f74829089f538a8307951e23e98206bca401109',
}
need = ledger.need


def inspect(root, name):
    lines = defaultdict(list)
    material = []
    observed = []
    h = hashlib.sha256()
    with (root/name/'server.log').open('rb') as f:
        for raw in f:
            h.update(raw)
            line = raw.decode('utf-8')
            if 'HY41V2' in line:
                kind, data = ledger.raw_event(line)
                lines[data['case']].append(line)
                observed.append((kind, data['case']))
            if name == 'slots2a1':
                if any(k in line for k in ledger.MATERIAL) or (
                        'ROOM card ' in line and ': weights ' not in line):
                    material.append(line)
    need(h.hexdigest() == PINS[name], 'unreviewed archive')
    if name == 'slots2a1':
        need(material == list(ledger.startup(2)), 'replicated plan differs from hardware')
        need(observed[:2] == [('BEGIN', 'a2633'), ('BEGIN', 'b3497')] and
             observed[2] == ('READER', 'b3497'), 'lost interleaving')
    return [ledger.strict.read_trace(raw)[case] for case, raw in lines.items()]


def prove(root):
    serial, batch = [inspect(root, name) for name in PINS]
    need([r['begin']['prompt'] for r in serial] == [2633, 3497, 2177, 2306, 2306, 2177, 3497, 2633]
         and len(batch) == 2, 'missing records')
    need(ledger.exact(serial[:4], serial[4:][::-1]) and ledger.exact(batch, serial[:2]),
         'archival control divergence')
    rejected = 0
    for i, record in enumerate(batch):
        # Alter the extracted object in memory only. Do not write modified
        # records to the archived run or a hardware-shaped transcript.
        for key in ('prompt', 'token', 'rank', 'reader', 'cache', 'selection', 'end'):
            x = deepcopy(record)
            if key == 'prompt':
                x['begin']['prompt'] -= 1
            if key == 'token':
                x['rows'][-1]['id'] ^= 1
            if key in ('rank', 'reader'):
                row = x['rows'][-1] if key == 'rank' else x['reader']
                bits, token = row['r1']
                row['r1'] = (f'{int(bits,16)^1:08x}', token)
            if key == 'cache':
                tile = x['tiles'][('verify', 41, 2)]
                tile['key'] = f'{int(tile["key"],16)^1:016x}'
            if key == 'selection':
                selection = x['selections'][('reader', 0)]
                selection[43], selection[44] = selection[44], selection[43]
            if key == 'end':
                x['end']['reason'] = 'stop'
            need(not ledger.exact(x, serial[i]), 'accepted divergent archive '+key)
            rejected += 1
    return dict(control_files=PINS, serial=len(serial), interleaved=len(batch),
                serial_repeat_exact=True, batch_exact=True, width2_arena_exact=True,
                rejected=rejected, tagged_host_executed=False, certified=False)


if __name__ == '__main__':
    print(json.dumps(prove(Path(sys.argv[1])), sort_keys=True))
