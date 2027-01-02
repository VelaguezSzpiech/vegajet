# SPDX-License-Identifier: AGPL-3.0-only
"""Offline checks for a later paired replay. Requires the staged parser."""
from compare import read_trace, require


def receipt(record, case, wire, phase):
    require(case.startswith('ask-') and record.get('cancel', {}).get('phase') == phase,
            'missing expected prefill cancellation')
    ident = case[4:]
    progress = 0
    for line in wire[:-1]:
        fields = line.split()
        require(len(fields) == 5 and fields[:2] == ['READ', ident] and
                all(f.isascii() and f.isdecimal() for f in fields[2:]), 'unexpected pipe event')
        n, total = map(int, fields[2:4])
        require(progress < n <= total == record['begin']['prompt'], 'invalid READ')
        progress = n
    require(wire and wire[-1] == f'END {ident} cancelled 0 0 0 0', 'wrong pipe END')
    expected = {'groups': 0, 'reader': record['cancel']['at'], 'recompute': record['begin']['prompt']}
    require(progress == expected[phase], 'pipe progress mismatch')


def exact(turn, cold):
    # read_trace removes only the case label. Compare all fields, including
    # source, reader presence, ordered selections, bit strings and terminal.
    for r in (turn, cold):
        b = r['begin']
        require(r['rows'] and b['source'] == 'miss' and not b['reused'] and
                not b['drafts'] and b['reset'] and b['detail'], 'not a detailed raw miss')
    for key in ('begin','reader','rows','tiles','selections','end'):
        require(turn[key] == cold[key], f'follow-up differs: {key}')


def pair(sequence, fresh, wire, phase):
    warm = read_trace(sequence, prefill=True)
    control = read_trace(fresh)
    require(len(warm) == 2 and len(control) == 1, 'expected cancel+follow versus one fresh')
    (case, aborted), (_, follow) = warm.items()
    receipt(aborted, case, wire, phase)
    # The replay profile pins --prompt-limit 512 and paired 128-row batches.
    require((phase == 'groups') == (aborted['begin']['prompt'] < 512), 'wrong reader path')
    require(phase != 'reader' or aborted['cancel']['at'] % 128 == 0, 'not a paired boundary')
    require(aborted['begin'] == follow['begin'] and follow['begin']['cache'] == 'live',
            'expected same-input live miss repeat')
    exact(follow, next(iter(control.values())))
