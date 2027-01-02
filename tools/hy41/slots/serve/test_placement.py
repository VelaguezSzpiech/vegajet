#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pure CPU placement checks, with archived signals and isolated fixtures.

Synthetic stream edits exist only in process. Nothing writes or promotes
any substitute for a device log.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import placement as p

need = p.need


def read(path, pin=None):
    data = path.read_bytes()
    if pin:
        need(hashlib.sha256(data).hexdigest() == pin, 'archive changed')
    return data.decode('utf-8')


def altered(seq, i, new):
    need(seq[i] != new, 'mutation did not change data')
    return seq[:i]+[new]+seq[i+1:]


def reject(call, *args):
    try:
        call(*args)
    except (ValueError, KeyError, TypeError, IndexError, OverflowError):
        return 1
    raise AssertionError(f'accepted fault in {call.__name__}')


def events(root):
    serial = read(root/'serialfour1a/server.log',
        '52ffd8855c61ee0bf1ca72d74743cf186f34f12aa1fe2330492b619dba4a6ad6').encode()
    m, = [x for x in p.attest.CHANNEL.finditer(serial) if x[2] == b'stderr']
    data = serial[m.end():m.end()+int(m[3])]
    need(hashlib.sha256(data).hexdigest() == m[4].decode(), 'archival supervisor digest')
    return data.decode()


def supervisor_tests(stderr):
    proof = p.pulses(stderr)
    need(proof['pulse_count'] == 814 and proof['loaded_modules']['per_rank'] == 197 and
         proof['child_launch']['pid'] == 866341, 'changed serial supervisor')
    checks = 0
    for a, b in (
        ('watcher trip 133', 'watcher trip 134'),
        ('HY41PULSE 2 ', 'HY41PULSE 02 '),
        ('HY41PULSE 2 ', 'HY41PULSE 3 '),
        (' 6715004209524 ', ' 6716004209524 '),
        (' 6715154444346 6715159066574 ', ' 6715009980000 6715010990000 '),
        (' 6715154444346 6715159066574 ', ' 6715154444346 6715700000000 '),
        (' 6715154444346 6715159066574 ', ' 6715007300000 6715008900000 '),
        (' 6715004294424 ', ' 6715004209000 '),
        ('49 50 113 0', '49 50 113 1'), ('49 50 113 0', '49 50 126 0'),
        ('[67, 76, 117]', '[67, 76, 118]'),
        ('HY41NATIVE 109638', 'HY41NATIVE 109637'),
        ('HY41NATIVE ', 'HY41SLOT DRAIN ns=1\nHY41NATIVE '),
        ('HY41NATIVE ', 'STAGE 0.1 s: table ready\nHY41NATIVE ')):
        need(a in stderr, 'missing supervisor anchor '+a)
        checks += reject(p.pulses, stderr.replace(a, b, 1))
    # stable_watcher_inputs sleeps 2 ms before publication on this paired
    # guard. Edit exactly one frame in memory, retaining all other evidence.
    markers = [s for s in stderr.splitlines() if s.startswith('HY41PULSE ')]
    for frame in (markers[0], markers[len(markers)//2], markers[-1]):
        words = frame.split()
        start = int(words[2])
        for duration in (0, 1, 1_999_999, 2_000_000, 2_000_001):
            trial = stderr.replace(frame, ' '.join(altered(words, 3, str(start+duration))), 1)
            if duration < 2_000_000:
                checks += reject(p.pulses, trial)
            else:
                need(p.pulses(trial)['pulse_count'] == len(markers), 'legal publication rejected')
    # A slow interlock check after iteration start may put the next
    # sample less than 150 ms away. The next iteration still has a bound.
    launch = dict(sequence=1, after_ns=220_000_000)
    good = [(1_000_000, 10_000_000, False), (210_000_000, 212_000_000, True),
            (340_000_000, 345_000_000, True), (370_000_000, 375_000_000, True)]
    need(p.cadence(good, launch) >= 519_999_990, 'impossible exit lower bound')
    checks += reject(p.cadence, altered(good, 1, (209_999_999, 212_000_000, True)), launch)
    checks += reject(p.cadence, altered(good, 3, (369_999_990, 375_000_000, True)), launch)
    return dict(pulses=proof['pulse_count'], modules=proof['loaded_modules']['per_rank']*3,
                rejected=checks)


def checkpoints(pair, width):
    known = [s for s in pair.splitlines() if s.startswith(p.STAGES)]
    need(len(known) == 17, 'archived startup count')
    if width == 4:
        # Project the six rounded capacities of the hybrid planner.
        # The real W4 service must supply its own stage and usage records.
        before = ('27.624', '27.562', '27.542', '28.372', '28.310', '28.281', '29.369')
        after = ('26.803', '26.741', '26.721', '27.551', '27.489', '27.460', '28.322')
        for left, right in zip(before, after):
            known = [line.replace(left, right) for line in known]
    return known


def fixture(root, width, pair, err):
    history = pair.splitlines()
    local = p.ledger.CAP[width]-(p.ledger.PUBLIC if width == 4 else 0)
    base = '0x181000000000'
    size = f'{local/2**30:.3f}' if width == 4 else '29.367'
    err = err.replace('slide=48 arena=29.367', 'slide=48 arena='+size)
    prefix = p.room(root, width)
    exchange = p.receipt.exchange_lines(base, local, p.campaign(width))
    first = f'START address {base}, context 262144, arena {size} GiB'
    labels = [s.rstrip() for s in p.ledger.startup(width)][1:]
    start = labels.index('draft weights on the cards: Q8_0 only')
    markers = prefix+exchange+[first]+labels
    if width == 2:
        historical = [line for line in history if line.startswith(p.SETUP) and not
                      line.startswith(('PRIVATE_', 'STRIPED_', 'address check:'))]
        need(historical == markers[1:], 'historical startup diverged')
    return markers, err, prefix+exchange+[first]+labels[:start]+checkpoints(pair, width)+labels[start+2:]


def launch_tests(width, markers, stderr, root):
    test = lambda data, err: p.layout(data, err, width, root)
    ok = test(markers, stderr)
    need(ok['slide'] == 48 and ok['packed_bos'] == (36 if width == 4 else 0),
         'incorrect layout')
    blocked = 0
    for i, line in enumerate(markers):
        blocked += reject(test, markers[:i]+markers[i+1:], stderr)
        blocked += reject(test, markers[:i+1]+markers[i:], stderr)
        if i:
            blocked += reject(test, markers[:i-1]+[line, markers[i-1]]+markers[i+1:], stderr)
    for i in range(6, 11):
        item = re.sub('0x[0-9a-f]+', lambda m: hex(int(m[0], 16)+0x200000), markers[i], count=1)
        blocked += reject(test, altered(markers, i, item), stderr)
    for src, dst in (('slide=48', 'slide=49'), ('START address', 'START addres'),
                     ('[vegajet::kfd] START', 'START')):
        need(src in stderr, 'KFD negative')
        blocked += reject(test, markers, stderr.replace(src, dst, 1))
    shifted = [x.replace('0x181000000000', '0x801000000000') for x in markers]
    blocked += reject(test, shifted, stderr.replace('0x181000000000 slide=48',
                                                    '0x801000000000 slide=256'))
    return blocked


def counters(root):
    history = read(root/'slots/serve/counts-v1/counts.txt',
                   'ef42518d6a7394377261bcb445dbde9927297b1881c93c6c77b929aacef749fe')
    expected = []
    for k in (1, 2, 3, 4):
        repeat = (0, 72, 84, 48, 12)[k]
        for rank in range(3):
            for age in range(2):
                expected.append([str(repeat), 'COUNTS', str(k), str(rank), str(age), str(597*k),
                                 '79' if k == 1 else '445', '0' if k == 1 else '41'])
    for k in (1, 2, 3, 4):
        expected.append([str((0,48,72,48,12)[k]), 'ROUTED', str(k), str(36*(5*k+1))])
    need([line.split() for line in history.splitlines()] == expected, 'counter coverage changed')
    # A fresh singleton pass and static 12-step two/four-way controls.
    for width, k, steps, total, walks in ((2,1,1,2028,0), (4,1,1,2244,0),
                                         (2,2,12,4917,123), (4,4,12,17571,123)):
        counter = p.Counts(width)
        for i in range(steps):
            owners = ','.join(f'{p.ledger.FIRST+q}:1:{q}:{2048+i}' for q in range(k))
            counter.step(dict(rows=owners, count=k, begin_ns=2*i+1, end_ns=2*i+2))
        proof = dict(steps_by_width={str(k): steps}, checked_launches=total,
                     walk_checks=walks, released_peer_buffers=36 if width == 4 else 0)
        footer, info = counter.verify(proof)
        need(info['fresh_bindings'] == 1 and len(footer) == 1+bool(walks)+(width==4),
             'static control drift')


def surroundings(root, width, report, text):
    """Keep archival data untouched. Exercise the grammar in memory only."""
    need(report['cpu_fixture'] and not report['certified'], 'lost synthetic classification')
    serial = read(root/'serialfour1a/server.log',
        '52ffd8855c61ee0bf1ca72d74743cf186f34f12aa1fe2330492b619dba4a6ad6')
    first, rest = serial.split('HY41 live ', 1)
    original, raw = rest.split('\n', 1)
    need(raw.startswith(first), 'non-identical outer reservation')
    metadata = json.loads(original)
    metadata['host'] = read(root/'slots/serve/sealed-tag-a4/COMMIT').strip()
    metadata['command'][11:11] = ['--chats', str(width), '--slot-width', str(width)]
    header = first+'HY41 live '+json.dumps(metadata)+'\n'+first
    head = p.launch_header(header, width)
    need(head['body_at'] == len(header) and head['job'] == metadata['job'], 'wrong header boundary')
    faults = 0
    for bad in ('\r', '\r\n', '\x00', '\v', '\f', '\x1c', '\x1d', '\x1e', '\x85',
                '\u2028', '\u2029'):
        faults += reject(p.channel, header.replace('\n', bad, 1))
    changed = metadata['initial']['epoch']
    faults += reject(p.launch_header, header.replace(str(changed), '1.0'), width)
    grant = json.loads(first)
    grant['job']['changed'] += 30
    faults += reject(p.launch_header, header.replace(first, json.dumps(grant, indent=2)+'\n'), width)
    for before, after in (('"ue": 0', '"ue": 1'), ('"ue": 0', '"ue": false'),
                          ('"de": 0', '"de": 0, "de": 0'), ('"watts": 200.0', '"watts": 201.0'),
                          ('"--slot-width"', '"--slot-Width"'), ('"channels": 1', '"channels": true'),
                          ('"job": {', '"job": {"fault": "RAS umc ue: 1",'),
                          ('"power_cap": 200', '"power_cap": 201'),
                          ('"mask": 7', '"mask": 3'), ('--stock', '--overlay'),
                          ('"uid": "a000000000000001"', '"uid": "a000000000000002"')):
        need(before in header, 'header mutation anchor '+before)
        faults += reject(p.launch_header, header.replace(before, after, 1), width)
    for mutation in ('RAS umc ue: 1\n'+header, first+header, header.replace(first,'',1),
                     header.replace('HY41 live ', 'blank\nHY41 live ')):
        faults += reject(p.launch_header, mutation, width)
    records = serial.splitlines()
    ready = next(line for line in records if line.startswith('ready on http://'))
    shutdown = next(line for line in records if line.startswith('HY41 shutdown '))
    memory = [line for line in records if line.startswith('RAM ')]
    exit_row = next(line for line in records if line.startswith('engine ended '))
    need(len(memory)==4, 'wrong memory frame')
    text = text.replace('HY41SLOT ACCEPT ', ready+'\nHY41SLOT ACCEPT ', 1)
    text = text.replace('HY41SLOT DRAIN ', shutdown+'\nHY41SLOT DRAIN ', 1)
    if width == 4:
        text = text.replace('STRIPED_RELEASE', '\n'.join(memory)+'\nSTRIPED_RELEASE')
    else:
        text += '\n'.join(memory)+'\n'
    full = header + text + exit_row + '\n'
    accept = lambda body: p.projection(body, width, report, envelope=head)
    accept(full)
    accept(full.replace('\n'.join(memory)+'\n', ''))
    # Validate that malformed trailing evidence fails at the relevant
    # checkpoint. The full incoming stream still carries the fixture's clocks.
    for marker in ('PRIVATE_MODE ', 'STAGE ', 'HY41SLOT READY ', ready, 'HY41SLOT ACCEPT ',
                   shutdown, 'HY41SLOT DRAIN ', 'address check:', memory[0], exit_row):
        need(marker in full, 'phase mutation anchor')
        faults += reject(accept, full.replace(marker, 'RAS umc ue: 1\n'+marker, 1))
    for before, after in ((shutdown, shutdown.replace('requested','signal')),
                          (memory[0], memory[1]), (memory[1], memory[1].replace('kB', 'MiB')),
                          (memory[3]+'\n', ''), (exit_row, 'engine ended with 75'),
                          (exit_row, exit_row+'\nextra output')):
        faults += reject(accept, full.replace(before, after, 1))
    return faults


def count_tests(root, width, setup, integrated):
    bulk = root/'slots/serve'
    path = bulk/'ledger-v5'/f'wave-{width}.log'
    report = json.loads(path.with_suffix('.json').read_text())
    need(report['cpu_fixture'] and not report['certified'], 'lost synthetic evidence marker')
    body = path.read_text().splitlines()
    need(body[0]+'\n' == p.ledger.MARKER, 'not a CPU fixture')
    # Independently recompute from ticket pivots and proved per-mask counts.
    ranks = Counter()
    routed = 0
    last = []
    for line in body:
        if not line.startswith('HY41SLOT STEP '):
            continue
        records = [s.rsplit(':', 1)[0] for s in line.split(' rows=')[1].split(',')]
        if records != last:
            ranks[len(records)] += 1
        if width == 4:
            routed += (0, 216, 396, 576, 756)[len(records)]
        last = records
    report['checked_launches'] = routed + sum(ranks[i]*n for i, n in
                                             enumerate((0, 2028, 4917, 6708, 8499)))
    report['walk_checks'] = 123*sum(ranks[k] for k in (2, 3, 4))
    report['released_peer_buffers'] = 36 if width == 4 else 0
    need(report['walk_checks'] > 0, 'unobserved multi-row step')
    suffix = [f'address check: {report["checked_launches"]} launches PASS',
              f'address check: of these {report["walk_checks"]} @walk launches '
              'with 16 rows a sending group, 0 with 8, each as its arm asks']
    if width == 4:
        suffix += ['STRIPED_RELEASE count=36']
    text = '\n'.join(setup+body[1:]+suffix)+'\n'
    before, calls, checks = p.projection(text, width, report)
    need(calls['fresh_bindings'] == sum(ranks.values()) and calls['routed'] == routed,
         'wrong address check counts')
    blocked = 0
    for key in ('ready_ns', 'drain_ns', 'checked_launches', 'walk_checks', 'released_peer_buffers'):
        blocked += reject(p.projection, text, width, {**report, key: report[key]+1})
    blocked += reject(p.projection, text.replace('0 with 8,', '1 with 8,'), width, report)
    blocked += reject(p.projection, text+'STAGE 1.0 s: table ready\n', width, report)
    blocked += reject(p.projection, text.replace(
        'PRIVATE_MODE ', 'STAGE 1.0 s: table ready\nPRIVATE_MODE '), width, report)
    blocked += reject(p.verify_admission, text, '', width, report)
    if integrated:
        result = p.monitor.stages(checks, width, 54_000_000_000)
        need(result['earliest_ready_ns'] == 49_305_500_000, 'missing STAGE lower bound')
        blocked += reject(p.projection, text.replace('STAGE 47.6', 'unrelated\nSTAGE 47.6'),
                          width, report)
        blocked += reject(p.monitor.stages, checks, width, result['earliest_ready_ns']-1)
        for i, line in enumerate(checks.splitlines(keepends=True)):
            blocked += reject(p.monitor.stages, checks.replace(line, '', 1), width, 54_000_000_000)
            blocked += reject(p.monitor.stages, checks.replace(line, line+line, 1), width, 54_000_000_000)
        for src, dst in (('14.6 s:', '50.0 s:'), ('49.3 s: table', '90.0 s: table'),
                         ('GiB used', 'MiB used'), ('card 1:', 'card 0:'),
                         ('with draft model: arena ', 'with draft model: arena 30.000')):
            need(src in checks, 'stage mutation anchor')
            blocked += reject(p.monitor.stages, checks.replace(src, dst, 1), width, 54_000_000_000)
    return before, calls, blocked, surroundings(root, width, report, text)


def run(root, integrated):
    counters(root)
    err = events(root)
    result = dict(cpu_fixture=True, hardware=False, certified=False, stages=integrated, counters=True,
                  retained_supervisor=supervisor_tests(err))
    real_pair = read(root/'slots2a1/server.log',
                     '6172c9ed0ccfa5240860cafb0f74829089f538a8307951e23e98206bca401109')
    raw_err = read(root/'slots2a1/supervisor.log',
                   '100600637b0a1f876ac9b971ef045c77638ed2fe3dc973815fe902226c55c4b3')
    for w in (2, 4):
        markers, errors, setup = fixture(root, w, real_pair, raw_err)
        failures = launch_tests(w, markers, errors, root)
        before, calls, checks, framing = count_tests(root, w, setup, integrated)
        need(before == markers, 'marker projection')
        result[str(w)] = dict(addresses=calls, launch_faults=failures, schedule_faults=checks,
                              framing_faults=framing)
    return result


if __name__ == '__main__':
    need(len(sys.argv) == 2, 'expected only the campaign root')
    print(json.dumps(run(Path(sys.argv[1]), True), sort_keys=True, indent=2))
