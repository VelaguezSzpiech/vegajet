#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen raw5 parser plus opt-in, terminal-only cancellation records.
A synthetic unmarked zero-commit turn is opt-in for failure transport tests.
Production prefill cancellation requires a native PREFILL_CANCEL marker.
"""
import math
import re
import struct


SCHEMAS = {
    'BEGIN': 'case input prompt context budget kv drafts reused source cache reset detail',
    'ROW': 'case at id r0 r1 r2',
    'READER': 'case at id r0 r1 r2',
    'SELECT': 'case phase at rank layer offset ids',
    'TILE': 'case phase at rank layer data raw key screen',
    'PREFILL_CANCEL': 'case phase at',
    'END': 'case count reason offered taken',
}
DIGESTS = {'input', 'data', 'raw', 'key', 'screen'}
TEXT = {'cache', 'case', 'phase', 'source', 'reason'}
RANKS = ('r0', 'r1', 'r2')
BOUNDS = (0, 40320, 80576, 120832)
TILE_KEYS = ('data', 'raw', 'key', 'screen')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse_line(line):
    parts = line.split()
    require(len(parts) >= 3 and parts[0] == 'HY41V2' and parts[1] in SCHEMAS, 'invalid event')
    kind = parts[1]
    result = {}
    for pair in parts[2:]:
        key, sep, s = pair.partition('=')
        require(sep and s and key not in result, 'invalid or duplicate field')
        if key in DIGESTS:
            require(re.fullmatch('[a-f0-9]{16}', s), 'invalid checksum')
        elif key == 'ids':
            require(re.fullmatch(r'[0-9]{1,6}(,[0-9]{1,6}){31}', s), 'invalid selection fragment')
            s = tuple(map(int, s.split(',')))
        elif key in TEXT:
            require(re.fullmatch('[a-zA-Z0-9_.-]+', s), 'invalid string')
        elif key in RANKS:
            require(re.fullmatch('[a-f0-9]{8}:[0-9]+', s), 'invalid rank result')
            bits, word = s.split(':')
            rank = RANKS.index(key)
            require(BOUNDS[rank] <= int(word) < BOUNDS[rank+1], 'word outside rank vocabulary')
            s = (bits, int(word))
        else:
            require(re.fullmatch('[0-9]{1,10}', s), 'invalid integer')
            s = int(s)
        result[key] = s
    require(result.keys() == set(SCHEMAS[kind].split()), 'missing or unknown field')
    if kind in ('ROW', 'READER'):
        values = [struct.unpack('!f', bytes.fromhex(result[k][0]))[0] for k in RANKS]
        require(all(map(math.isfinite, values)), 'non-finite best value')
        best = max(range(3), key=values.__getitem__)
        require(result[RANKS[best]][1] == result['id'], 'incorrect winner or tie order')
    return kind, result


def read_trace(lines, *, prefill=False, cancelled=False, synthetic_zero=False):
    require(all(type(x) is bool for x in (prefill,cancelled,synthetic_zero)), 'invalid cancel policy')
    require(not synthetic_zero or prefill and cancelled, 'synthetic transport fixture must opt into both modes')
    traces = {}
    current = None
    no = 0
    try:
        for no, line in enumerate(lines, 1):
            if 'HY41V2' not in line:
                continue
            require(line.startswith('HY41V2 ') and line.endswith('\n'), 'truncated trace line')
            kind, fields = parse_line(line)
            name = fields.pop('case')
            if kind == 'BEGIN':
                require(current is None and name not in traces, 'overlapping or duplicate request')
                current = name
                b = fields
                require(0 < b['prompt'] < b['context'] <= 1048576, 'invalid prompt/context')
                require(0 < b['budget'] <= b['context']-b['prompt'], 'invalid generation budget')
                require(b['kv'] in (5, 6, 8, 16), 'invalid KV precision')
                require(b['reused'] < b['prompt'], 'invalid reused row count')
                require(b['cache'] in ('off','live','ram'), 'unknown cache mode')
                require(b['cache'] != 'off' or b['reused'] == 0, 'cache hit while disabled')
                require(b['source'] != 'ram' or b['cache'] == 'ram', 'unrequested RAM cache')
                require(b['source'] in ('miss','live','ram','snapshot'), 'unknown cache source')
                require((b['source'] == 'miss') == (b['reused'] == 0), 'inconsistent cache source')
                require(all(b[k] in (0, 1) for k in ('drafts','reset','detail')), 'bad switch')
                record = traces[name] = dict(begin=b, rows=[], reader=None, tiles={}, selections={})
                continue
            require(name == current, 'event outside active request')
            rows = record['rows']
            require('cancel' not in record or kind == 'END', 'event after cancellation marker')
            if kind == 'PREFILL_CANCEL':
                phase, pos = fields['phase'], fields['at']
                require(prefill and not rows and phase in ('reader','groups','recompute'), 'not prefill cancellation')
                require(b['reused'] <= pos < b['prompt'], 'invalid prefill progress')
                require(phase != 'reader' or (pos > b['reused'] and pos % 64 == 0), 'not a reader boundary')
                require((phase == 'recompute') == bool(record['reader']), 'reader evidence mismatch')
                if phase == 'recompute':
                    require(b['prompt'] > 2048 and pos == b['prompt']-1, 'not a far recompute')
                record['cancel'] = fields
            elif kind == 'ROW':
                require(fields['at'] == b['prompt'] + len(rows), 'wrong absolute position')
                require(len(rows) < b['budget'], 'too many commits')
                rows.append(fields)
            elif kind == 'READER':
                require(not rows and not record['reader'] and fields['at'] == b['prompt'], 'reader order')
                record['reader'] = fields
            elif kind == 'SELECT':
                require(b['detail'] and fields['phase'] in ('reader', 'verify') and b['prompt'] > 2048,
                        'bad selection phase')
                require(fields['at'] == b['prompt']-1 and fields['rank'] < 3 and fields['layer'] == 41,
                        'bad selection coordinates')
                group = record['selections'].setdefault((fields['phase'],fields['rank']), [])
                require(len(group) == fields['offset'] and len(group) < 512, 'selection out of order')
                group.extend(fields['ids'])
            elif kind == 'TILE':
                require(b['detail'] and fields['phase'] in ('reader', 'verify'), 'bad tile phase')
                require(fields['at'] == b['prompt'] - 1 and fields['rank'] < 3 and
                        fields['layer'] < 42, 'tile coordinate out of range')
                coord = (fields['phase'], fields['layer'], fields['rank'])
                require(coord not in record['tiles'], 'duplicate tile')
                record['tiles'][coord] = {k:fields[k] for k in TILE_KEYS}
            else:
                if not rows and 'cancel' not in record and synthetic_zero:
                    require(not record['reader'] and not record['tiles'] and not record['selections'],
                            'unmarked partial prefill')
                    record['cancel'] = dict(phase='synthetic', at=0)
                if 'cancel' in record:
                    require(fields == dict(count=0, reason='cancelled', offered=0, taken=0), 'bad cancellation terminal')
                else:
                    if fields['reason']=='cancelled':
                        require(cancelled and 0<len(rows)<b['budget'], 'unmarked zero or late cancellation')
                    else:
                        require(fields['reason'] in ('stop','length'), 'incomplete request or invalid stop')
                    require(fields['count'] == len(rows) and rows, 'incorrect commit count')
                require(fields['reason'] != 'length' or len(rows) == b['budget'], 'short completion')
                require('cancel' in record or fields['taken'] <= min(len(rows)-1, fields['offered']), 'invalid draft count')
                require(b['drafts'] or fields['offered'] == 0, 'draft work in raw request')
                if record['reader'] and b['prompt'] <= 2048:
                    require(record['reader'] == rows[0], 'near reader does not match first commit')
                phases = set()
                if b['detail']:
                    if record['reader']:
                        phases.add('reader')
                    if 'cancel' not in record and (not record['reader'] or b['prompt'] > 2048):
                        phases.add('verify')
                require(set(record['tiles']) == {(p,l,c) for p in phases for l in range(42)
                        for c in range(3)}, 'missing tile or extra phase')
                selections = record['selections']
                require(set(selections) == {(p,c) for p in phases for c in range(3)
                        if b['prompt'] > 2048}, 'missing selection')
                for (phase,c), group in selections.items():
                    own = (b['prompt']-1)//4
                    require(len(group) == len(set(group)) == 512 and group[-1] == own and
                            max(group) == own, 'incomplete, duplicate or noncausal selection')
                    require(group == selections[(phase,0)], 'inconsistent selection across ranks')
                record['end'] = fields
                current = None
    except ValueError as exc:
        raise ValueError(f'line {no}: {exc}') from exc
    require(bool(traces) and current is None, 'no complete trace or truncated request')
    return traces


def compare(left, right, raw_off=False):
    require(all('cancel' not in r and r['end']['reason']!='cancelled' for r in (left,right)),
            'cannot compare cancelled turns as completions')
    a, b = left['begin'], right['begin']
    for k in ('input','prompt','context','budget','kv','detail'):
        require(a[k] == b[k], f'cannot align different {k}')
    if raw_off:
        require(not any(x['drafts'] or x['reused'] or x['cache'] != 'off' for x in (a,b)), 'expected raw/cache-off')
    aa, bb = left['rows'], right['rows']
    verdict = dict(left=len(aa), right=len(bb), ids_equal=True, bits_equal=True,
                   stop_equal=left['end']['reason'] == right['end']['reason'],
                   first_difference=None, reader_equal=None, first_tile_difference=None, first_selection_difference=None)
    if left['reader'] and right['reader']:
        verdict['reader_equal'] = left['reader'] == right['reader']
    for x, y in zip(aa, bb):
        if x['id'] != y['id']:
            verdict['ids_equal'] = False
        for rank, k in enumerate(RANKS):
            if x[k] != y[k]:
                verdict['bits_equal'] = False
                if verdict['first_difference'] is None:
                    verdict['first_difference'] = {'position':x['at'], 'rank':rank,
                                                   'left':x[k], 'right':y[k]}
    if len(aa) != len(bb):
        verdict['bits_equal'] = verdict['ids_equal'] = False
        if verdict['first_difference'] is None:
            verdict['first_difference'] = {'position':a['prompt']+min(len(aa),len(bb)), 'missing':True}
    ta, tb = left['tiles'], right['tiles']
    verdict['common_tiles'] = len(ta.keys() & tb.keys())
    for coord in sorted(ta.keys() & tb.keys()):
        if ta[coord] != tb[coord]:
            verdict['first_tile_difference'] = dict(phase=coord[0], layer=coord[1], rank=coord[2],
                    fields=[k for k in TILE_KEYS if ta[coord][k] != tb[coord][k]])
            break
    sa, sb = left['selections'], right['selections']
    for phase,rank in sorted(sa.keys() & sb.keys()):
        x,y = sa[phase,rank], sb[phase,rank]
        if x != y:
            i = next(i for i in range(len(x)) if x[i] != y[i])
            verdict['first_selection_difference'] = dict(phase=phase, rank=rank, index=i,
                                                          left=x[i], right=y[i])
            break
    verdict['commits_match'] = all(verdict[k] for k in ('ids_equal','bits_equal','stop_equal'))
    verdict['diagnostic_match'] = (verdict['commits_match'] and verdict['reader_equal'] is not False
                                   and not verdict['first_tile_difference'] and not verdict['first_selection_difference'])
    return verdict
