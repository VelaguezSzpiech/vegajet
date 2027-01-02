#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only synthetic histories through the real tagged slot owner and adapter.

The fixture uses 120 us sleep per long tile and 4 ms per lead token to
make the overlap and cancellation windows observable. No GPU dispatch.
"""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
SV = HERE.parent
SZ = Path(os.environ['DEV_BULK']).resolve() / 'builds/hy41/cert-1229-1229/slots/serve'
SEAL = SZ / 'sealed-tag-a4/build/engines/hy41'
BASE = SZ / 'tag-proof-opt-a/check-driver'
PINS = {
    BASE: '2a8b2a681215ee63f15bfceaea352ede57dd0a8a1cf251b9391e37cf727dcba4',
    SEAL/'independent.py': '5e4598413253003e2473e5aa5b9b999769f615f5438bc61d8152b9ff00db2148',
    SV/'test_driver.py': '75375fe9454da72f846a61c3140e953df5a8af4d41a2765ea2930fcb892008c4',
    SV/'ledger.py': '3308c962aa8f8fb1e4cffe75003c38cb704442e518901a276e4e7e2402611d5a',
}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def need(value, message):
    if not value:
        raise ValueError(message)

for p, digest in PINS.items():
    need(p.is_file() and sha(p) == digest, f'unexpected fixture {p}')
sys.path[:0] = [str(SEAL), str(SV)]
import test_driver as driver
import ledger

@dataclass(frozen=True)
class Case:
    n: int
    budget: int
    last: int
    first: int = 0

    def ids(self):
        return [self.first] + ([119999] if self.n >= 65536 else [17])*(self.n-2) + [self.last]

    def oracle(self):
        return driver.oracle(self.last, self.n, self.budget)


class Client:
    def __init__(self, pipe, case):
        self.case = case
        self.timing = {}
        self.generator = pipe.ask(case.ids(), case.budget, False, ' off', timings=self.timing)
        self.tokens = []
        self.reason = None
        self.progress = 0
        self.closed = False
        self.key = None

    def advance(self, kind, floor=1):
        need(not self.closed, 'inactive pipe client')
        for row in self.generator:
            if row[0] == 'WAIT':
                continue
            if self.key is None:
                self.key = int(self.timing['native_request'])
            need(self.key == int(row[1]), 'wrong mailbox')
            if row[0] == 'READ':
                self.progress = min(self.progress+128, self.case.n)
                need(int(row[2]) == self.progress and int(row[3]) == self.case.n, 'wrong read step')
            elif row[0] == 'TOK':
                self.tokens.append(int(row[2]))
            elif row[0] == 'END':
                self.reason = row[2]
                need(kind == 'END', 'early termination')
            if row[0] == kind and (kind != 'READ' or self.progress >= floor):
                return self
        raise ValueError(f'no {kind}')

    def close(self, cancel=False):
        if not cancel:
            self.advance('END')
        self.generator.close()
        self.closed = True
        want = self.case.oracle()
        need(self.tokens == want[:len(self.tokens)], 'wrong synthetic IDs')
        if cancel:
            need(self.reason is None and len(self.tokens) < len(want), 'STOP after EOS')
            self.reason = 'cancelled'
        else:
            need(self.tokens == want and self.reason == ('stop' if want[-1] in ledger.STOP else 'length'),
                 'unexpected output length or reason')
        return self


@contextmanager
def connected(exe, width, log):
    with driver.process(exe, width, log) as (p, sender, reader):
        pipe = driver.IndependentPipe(width, 0)
        pipe.attach(p, sender, reader)
        until = time.monotonic() + 8
        while not pipe.context and p.poll() is None and time.monotonic() < until:
            time.sleep(.005)
        need(pipe.context == 262144, 'startup')
        made = []
        def start(case):
            client = Client(pipe, case)
            made.append(client)
            return client

        yield made, start
        need(all(c.closed and c.key == ledger.FIRST+i for i, c in enumerate(made)), 'unfinished clients')
        need(pipe.inflight() == 0 and not pipe.gone.is_set(), 'unclean active pipe')
        sender.close()
        pipe._listener.join(8)
        need(pipe.gone.is_set(), 'listener failed to drain')
    pattern = r'CPU_FIXTURE zero_checked=[1-9]\d* copies_checked=\d+\n'
    if exe != BASE:
        pattern = r'CPU_SEGMENTS reads=[1-9]\d* resumes=\d+\n'+pattern
    need(re.fullmatch(pattern, log.with_suffix('.err').read_text()) is not None, 'incomplete copy proof')


def validate(log, width, made, quantum, references=None, passes=0):
    records = {}
    expected = {}
    for c in made:
        ref = references[c.case] if references and c.reason != 'cancelled' else None
        expected[c.key] = ledger.Request(c.case.ids(), c.case.budget, c.reason, ref)
    with log.open('rb') as lines:
        if quantum:
            from interleave import read_interleaved
            result = read_interleaved(lines, expected, width, records.__setitem__, quantum, passes)
        else:
            result = ledger.read_ledger(lines, expected, width, allow_fixture=True, on_trace=records.__setitem__)
    need(set(records) == set(expected), 'missing trace')
    for c in made:
        r = records[c.key]
        n = len(r['rows'])
        need(n == len(c.tokens) + c.timing.get('discarded', 0), 'mismatched cancellation count')
        need([row['id'] for row in r['rows']] == c.case.oracle()[:n], 'native IDs')
        if not references or c.reason != 'cancelled':
            continue
        ref = references[c.case]
        need(ledger.exact(r['begin'], ref['begin']), 'wrong prefill input')
        if not n:
            need(r['cancel']['phase'] == 'reader' and 0 < r['cancel']['at'] < c.case.n and
                 r['cancel']['at'] % 128 == 0 and not r['reader'], 'not reader cancellation')
        else:
            need(ledger.exact(r['rows'], ref['rows'][:n]) and
                 all(ledger.exact(r[k], ref[k]) for k in ('reader', 'tiles', 'selections')),
                 'cancelled history diverged')
    return result, records


def cases(width):
    active = [Case(2049 + 103*j, 512, 231+j, 98764 if j == 0 else 0) for j in range(width-1)]
    long = [Case(65537, 12, 771, 98765), Case(258048, 4096, 772, 98765)]
    rotate = [Case(2211 + 103*j, 24, 321+j, 98764) for j in range(width)]
    follow = Case(2207, 12, 120025, 98764)
    return active, long, rotate, follow


def serial(log, width):
    active, long, rotate, follow = cases(width)
    with connected(BASE, width, log) as (made, start):
        for case in [*active, *long, *rotate, follow]:
            start(case).close()
    result, records = validate(log, width, made, 0)
    need(set(result['steps_by_width']) == {'1'}, 'not serial')
    return {c.case:records[c.key] for c in made}


def measure(log, result, lead, arriving, quantum):
    requests = result['requests']
    incoming = requests[str(arriving.key)]
    prior = requests[str(lead.key)]
    load, start = incoming['load_ns'], incoming['start_ns']
    need(prior['first_ns'] < incoming['accepted_ns'] <= load < start, 'no pre-existing decode')
    frontier = 0
    served = []
    steps = Counter()
    read_rows = 0
    tiles = 0
    with log.open() as lines:
        for line in lines:
            if not line.startswith('HY41SLOT '):
                continue
            kind, q = ledger.parse_life(line)
            if kind == 'READ' and q['id'] == arriving.key:
                tiles += 1
                read_rows += q['done']-frontier
                frontier = q['done']
            elif kind == 'STEP' and load <= q['begin_ns'] < start:
                steps[q['count']] += 1
            elif kind == 'TOK' and q['id'] == lead.key:
                served.append((q['ns'], frontier))
    before = [t for t, f in served if t < load]
    after = [(t, f) for t, f in served if t >= load]
    need(before and after and read_rows == arriving.case.n and tiles == (read_rows+127)//128,
         'no measurable overlap')
    delay, rows = after[0]
    need(rows == (quantum or arriving.case.n), 'wrong scheduling stride')
    need((not steps) == (not quantum), 'outstanding decoder never serviced')
    need(len(served) == lead.case.budget, 'lead did not finish')
    return dict(prompt=read_rows, tiles=tiles, first_blocked_rows=rows,
                max_rows_between_commits=max(f-g for (_, g), (_, f) in zip(served, served[1:])),
                steps_in_reader={str(k): v for k,v in steps.items()},
                lead_at_load=len(before), lead_in_reader=sum(load <= t < start for t, _ in served),
                lead_commit_ns_after_load=delay-load, lead_gap_ns=delay-before[-1],
                lead_longest_gap_ns=max(b-a for (a,_),(b,_) in zip(served, served[1:])),
                lead_completed_before_reader=prior['last_ns'] < start,
                reader_wall_ns=start-load, arriving_first_ns_after_load=incoming['first_ns']-load,
                arriving_budget=arriving.case.budget, arriving_commits=incoming['count'])


def exercise(exe, width, log, references, quantum, passes):
    active, long, rotate, follow = cases(width)
    waves = []
    with connected(exe, width, log) as (made, start):
        for case in long:
            group = [start(c).advance('TOK') for c in active]
            arrival = start(case).close()
            for client in group:
                client.close()
            waves.append((group[0], arrival))
        lead = start(active[0]).advance('TOK')
        cancelled = start(long[1]).advance('READ', 768).close(cancel=True)
        lead.close(cancel=True)
        group = [start(c).advance('TOK') for c in rotate]
        group[0].close(cancel=True)
        replacement = start(follow).close()
        for client in group[1:]:
            client.close()
    result, records = validate(log, width, made, quantum, references, passes)
    reads, resumes = len(made), 0
    if quantum:
        fields = log.with_suffix('.err').read_text().splitlines()[0].split()[1:]
        reads, resumes = (int(field.split('=')[1]) for field in fields)
        need(reads == len(made)+resumes and
             abs(resumes-result['interrupted_decodes']) <= 1, 'reader resumption count')
    requests = result['requests']
    moved = requests[str(group[-1].key)]
    need(moved['moves'] == 1 and requests[str(replacement.key)]['final_slot'] == 0,
         'no real relocation into vacated home')
    need(requests[str(cancelled.key)]['progress'] >= 768, 'late reader cancelled too soon')
    return dict(width=width, jobs=len(made), cpu_fixture=True, hardware=False, certified=False,
                steps_by_width=result['steps_by_width'], moves=sum(r['moves'] for r in requests.values()),
                reader_calls=reads, resumes=resumes,
                cancellation_frontier=requests[str(cancelled.key)]['progress'],
                cancellation_commits=[requests[str(c.key)]['count'] for c in (lead, group[0])],
                all_serial_equal_or_cancelled_prefix=True, log_sha256=sha(log),
                commits=sum(len(r['rows']) for r in records.values()),
                waves=[measure(log, result, *w, quantum) for w in waves], requests=requests)


def main():
    out = Path(sys.argv[1]).resolve()
    need(out.parent == SZ/'mixed' and not out.exists(), 'need fresh private mixed directory')
    out.mkdir(mode=0o700)
    exe, quantum, passes = BASE, 0, 0
    if len(sys.argv) > 2:
        from private_driver import candidate
        exe, quantum, passes = candidate(Path(sys.argv[2]).resolve(), int(sys.argv[3]), int(sys.argv[4]))
    results = {}
    for width in (2,4):
        serial_log = out/f'serial-{width}.log'
        refs = serial(serial_log, width)
        result = exercise(exe, width, out/f'mixed-{width}.log', refs, quantum, passes)
        result['serial_log_sha256'] = sha(serial_log)
        results[str(width)] = result
        print(json.dumps({k:v for k,v in result.items() if k != 'requests'}, sort_keys=True), flush=True)
    for p,digest in PINS.items():
        need(sha(p) == digest, 'source or driver changed')
    summary = dict(source=sha(Path(__file__)), cpu_fixture=True, hardware=False, certified=False,
                   quantum=quantum, passes=passes,
                   pins={str(p.relative_to(SZ) if p.is_relative_to(SZ) else p.name): v
                                        for p,v in PINS.items()}, driver=sha(exe), results=results)
    (out/'results.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    print('PASS CPU-only mixed reader/decode, histories, cancellation and move', sha(out/'results.json'))

if __name__ == '__main__':
    main()
