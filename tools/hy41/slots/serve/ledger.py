#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Streaming private HY41 native lifecycle and exact-output verifier.

Supply the original engine stdout with newlines. This module has no device
access. The caller verifies the sealed process, HTTP, thermal and job proof.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import importlib.util
from pathlib import Path
import re
import struct
from typing import Iterable

STRICT = Path(__file__).resolve().parents[2] / 'determinism' / 'cancel' / 'strict.py'
STRICT_SHA = 'f281e886792d44de6df9c3c9bdc8678d7a6ea3b6378be58fcadc53a9daedf363'
if hashlib.sha256(STRICT.read_bytes()).hexdigest() != STRICT_SHA:
    raise RuntimeError('unreviewed raw parser')
_spec = importlib.util.spec_from_file_location('hy41_slot_strict', STRICT)
strict = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(strict)

FIRST = 100000000000
STOP = {120025, 120000}
FIELDS = {
    'READY': 'capacity context ns',
    'DRAIN': 'ns',
    'STEP': 'epoch count begin_ns end_ns rows',
    **{kind: ('id gen slot count ns ' + extra).rstrip() for kind, extra in {
        'ACCEPT': '', 'LOAD': 'epoch prompt budget', 'READ': 'done total',
        'START': 'prompt_ms', 'MOVE': 'epoch from_gen', 'TOK': 'epoch row at token',
        'END': 'reason rounds first_ns last_ns'}.items()}}
MARKER = 'CPU_FIXTURE synthetic ranks and addresses only\n'
NUMBER = re.compile(r'0|[1-9][0-9]{0,19}')
# Exact pinned arena accounting used by canary_slots.py and stripe_results.py.
SERIAL = (28554136576, 28487334144, 28455893248)
BEHIND = (3450465280, 3450251776, 3440585216)
EXTRA = {2: 2340096000, 4: 1458456576}
CAP = {2: 31534874624, 4: 32264765440}
PUBLIC = 1853964288
MATERIAL = ('BOUNDED_ROOM', 'STRIPED_BO', 'STRIPED_TAKEN', 'draft weights on ', 'ORDER of the weights:')


def startup(width):
    yield f'BOUNDED_ROOM slots={width} context=262144 bytes={CAP[width]} reserve=209715200\n'
    if width == 4:
        for m in range(1, 4):
            for i, layer in enumerate((0, *range(1, 42, 4))):
                yield f'STRIPED_BO slot={m} layer={layer} owner={(i+m-1)%3} bytes={PUBLIC//12}\n'
    yield 'draft weights on the cards: Q8_0 only\n'
    yield 'ORDER of the weights: decode, 477 + 477 + 477 places held\n'
    for c, base in enumerate(BEHIND):
        yield f'ROOM card {c}: {base+EXTRA[width]} bytes behind the weights before the prefill\n'
    for c, base in enumerate(SERIAL):
        local = base+EXTRA[width]
        yield f'ROOM card {c}: {local} bytes taken of the arena\n'
        if width == 4:
            yield f'STRIPED_TAKEN rank={c} local={local} public={PUBLIC} total={local+PUBLIC}\n'


def need(ok, text):
    if not ok:
        raise ValueError(text)


@dataclass(frozen=True)
class Request:
    ids: Iterable[int]
    budget: int
    reason: str = 'complete'
    reference: dict | None = None


def prompt_digest(ids):
    # FNV is the native localization field. Also keep a standard digest
    # of the caller's expected token bytes for the outer evidence package.
    value = 14695981039346656037
    h = hashlib.sha256()
    n = 0
    block = bytearray()
    for token in ids:
        need(type(token) is int and 0 <= token < 120832 and n < 258048, 'invalid input vector')
        block += struct.pack('<I', token)
        n += 1
        if len(block) == 16384:
            h.update(block)
            for x in block:
                value = ((value ^ x) * 1099511628211) & 0xffffffffffffffff
            block.clear()
    h.update(block)
    for x in block:
        value = ((value ^ x) * 1099511628211) & 0xffffffffffffffff
    need(n >= 2049, 'requires deep prompt')
    return n, f'{value:016x}', h.hexdigest()


def number(s):
    need(NUMBER.fullmatch(s) is not None, 'noncanonical integer')
    ans = int(s)
    need(ans < 1 << 64, 'counter overflow')
    return ans


def exact(a, b):
    """Keep int counters distinct from bools and floats even in tuple keys."""
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return (a.keys() == b.keys() and
                all(exact(k, j) and exact(a[k], b[j]) for k, j in
                    zip(sorted(a, key=repr), sorted(b, key=repr))))
    if type(a) in (tuple, list):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def raw_event(line):
    kind, q = strict.parse_line(line)
    def show(k):
        value = q[k]
        if k in strict.RANKS:
            return f'{value[0]}:{value[1]}'
        if k == 'ids':
            return ','.join(map(str, value))
        return str(value)
    rendered = ' '.join(f'{key}={show(key)}' for key in strict.SCHEMAS[kind].split())
    need(line == f'HY41V2 {kind} {rendered}\n', 'noncanonical raw trace record')
    return kind, q


def parse_life(line):
    parts = line[:-1].split(' ')
    need(len(parts) >= 3 and parts[0] == 'HY41SLOT' and parts[1] in FIELDS, 'invalid lifecycle marker')
    kind = parts[1]
    result = {}
    for pair in parts[2:]:
        key, sep, word = pair.partition('=')
        need(sep and word and key not in result, 'duplicate or missing field')
        result[key] = word if key in ('reason', 'rows') else number(word)
    need(list(result) == FIELDS[kind].split(), 'missing, reordered or extra lifecycle fields')
    return kind, result


@dataclass
class Track:
    key: int
    expected: Request
    n: int
    fnv: str
    sha: str
    accepted: int
    gen: int = 0
    slot: int = 4
    load: int = 0
    read: int = 0
    frontier: int = 0
    started: int = 0
    reader: bool = False
    count: int = 0
    first: int = 0
    last: int = 0
    first_sent: int = 0
    last_sent: int = 0
    moves: int = 0
    full: int = 0
    widths: Counter = field(default_factory=Counter)
    lines: list = field(default_factory=list)
    digest: object = field(default_factory=hashlib.sha256)
    ranks: object = field(default_factory=hashlib.sha256)
    stop: bool = False
    cancel: bool = False
    parity: bool = False

    def summary(self, end, reason, fixture):
        span = self.last - self.first
        return dict(id=self.key, prompt=self.n, budget=self.expected.budget,
                    prompt_sha256=self.sha, accepted_ns=self.accepted, load_ns=self.load,
                    last_read_ns=self.read, start_ns=self.started, first_ns=self.first, last_ns=self.last,
                    first_sent_ns=self.first_sent, last_sent_ns=self.last_sent, end_ns=end,
                    ttft_ns=self.first_sent - self.accepted if self.first_sent else None,
                    decode_ns=span, decode_tps=(self.count-1)*1e9/span if span and not fixture else None,
                    count=self.count, rounds=max(self.count-1, 0), reason=reason,
                    final_slot=self.slot, final_generation=self.gen, moves=self.moves,
                    progress=self.frontier, full_width_steps=self.full,
                    committed_widths={str(k): v for k, v in self.widths.items()},
                    ids_sha256=self.digest.hexdigest(), rank_words_sha256=self.ranks.hexdigest(),
                    exact_reference=self.parity if self.expected.reference is not None else None)


class Ledger:
    def __init__(self, expected, width, fixture, on_trace):
        need(type(width) is int and width in (2, 4), 'invalid private width')
        need(type(fixture) is bool and type(expected) is dict and expected, 'expected request map')
        need(all(type(k) is int and FIRST <= k < FIRST + len(expected) and k < 10**12
                 and isinstance(v, Request) and type(v.budget) is int and v.budget in (12, 24, 512, 4096)
                 and v.reason in ('complete', 'length', 'stop', 'cancelled')
                 for k, v in expected.items()), 'invalid request identity or limit')
        self.expected, self.width, self.fixture, self.on_trace = expected, width, fixture, on_trace
        self.mode = self.drained = False
        self.clock = self.ready = self.checked = self.epoch = 0
        self.admission = deque(() if fixture else startup(width))
        self.released = self.walk = 0
        self.next_id = FIRST
        self.held = {}
        self.queue = deque()
        self.slots = {}
        self.gen = [0] * width
        self.loader = None
        self.yield_reader = False
        self.pending = deque()
        self.row = self.diag = self.due = self.ending = None
        self.steps = Counter()
        self.current = None
        self.cohort = None
        self.overlap = []
        self.report = {}

    def time(self, t):
        need(t > 0 and t >= self.clock, 'noncausal native clock')
        self.clock = t

    def next_epoch(self, q):
        need(not self.pending and not self.loader and q['epoch'] == self.epoch+1, 'overlapping or stale epoch')
        self.epoch += 1

    def step(self, q):
        self.next_epoch(q)
        need(self.yield_reader or not self.queue or len(self.slots) == self.width,
             'reader starved despite an available private home')
        self.yield_reader = False
        self.time(q['begin_ns'])
        self.time(q['end_ns'])
        need(q['end_ns'] > q['begin_ns'], 'empty target pass')
        rows = [tuple(number(v) for v in m.split(':')) for m in q['rows'].split(',')]
        wanted = [(t.key, t.gen, s, t.n+t.count-1) for s, t in sorted(self.slots.items())]
        need(len(rows) == q['count'] and 0 < len(rows) <= self.width and rows == wanted,
             'wrong generation, live set, slot or absolute position')
        need(all(t.started and t.count < t.expected.budget and not t.stop for t in self.slots.values()),
             'launch without active private home')
        members = [r[0] for r in rows]
        self.pending = deque(enumerate(members))
        self.current = dict(keys=members, start=q['begin_ns'], end=q['end_ns'], clean=True)
        self.steps[len(rows)] += 1

    def finish_row(self, t, committed):
        need(self.pending and self.pending[0][1] == t.key, 'commit outside the current row')
        self.pending.popleft()
        step = self.current
        step['clean'] &= committed
        if committed:
            t.widths[len(step['keys'])] += 1
        if self.pending:
            return
        members = step['keys']
        if step['clean'] and len(members) == self.width:
            for k in members:
                if k in self.held:
                    self.held[k].full += 1
                else:
                    # An earlier row can retire within the same TP3 pass.
                    self.report[str(k)]['full_width_steps'] += 1
            if self.cohort is None or self.cohort['ids'] != members:
                self.cohort = dict(ids=members, steps=0, first_epoch=self.epoch,
                                   begin_ns=step['start'], first_ns=step['end'])
                self.overlap.append(self.cohort)
            self.cohort['steps'] += 1
            self.cohort['last_epoch'] = self.epoch
            self.cohort['last_ns'] = step['end']
        else:
            self.cohort = None
        self.current = None

    def accept(self, q):
        key = q['id']
        need(key == self.next_id and key in self.expected and len(self.queue) < 12 and
             (q['gen'], q['slot'], q['count']) == (0, 4, 0), 'invalid acceptance or queue overflow')
        spec = self.expected[key]
        self.held[key] = Track(key, spec, *prompt_digest(spec.ids), q['ns'])
        self.next_id += 1
        self.queue.append(key)

    def home(self, t, kind, q):
        self.next_epoch(q)
        s = q['slot']
        need(not self.slots or not self.yield_reader, 'reader failed to yield a target pass')
        empty = set(range(self.width)) - self.slots.keys()
        need(empty and s == max(empty) and q['gen'] == self.gen[s]+1, 'busy or stale private home')
        if kind == 'LOAD':
            need(self.queue and self.queue[0] == t.key and 0 in empty and not t.load and
                 q['prompt'] == t.n and q['budget'] == t.expected.budget, 'wrong reader request')
            self.queue.popleft()
            self.loader = t.key
            self.yield_reader = True
            t.load = q['ns']
        else:
            need(s and t.started and self.slots.get(0) is t and q['from_gen'] == t.gen, 'invalid transfer')
            del self.slots[0]
            t.moves += 1
        self.gen[s] = t.gen = q['gen']
        self.slots[s] = t
        t.slot = s

    def token(self, t, q):
        need(self.pending and self.row == (t.key, q['at'], q['token']) and t.started and
             self.pending[0] == (q['row'], t.key) and q['epoch'] == self.epoch and
             q['at'] == t.n+t.count and t.count < t.expected.budget, 'commit disagrees with TP3 row')
        self.row = None
        t.count += 1
        t.digest.update(struct.pack('<I', q['token']))
        t.last = self.current['end']
        t.last_sent = q['ns']
        if not t.first:
            t.first, t.first_sent = t.last, t.last_sent
        t.stop = q['token'] in STOP
        if t.stop or t.count == t.expected.budget:
            self.due = (t.key, 'stop' if t.stop else 'length')
        self.finish_row(t, True)

    def lifecycle(self, kind, q):
        if kind == 'STEP':
            self.step(q)
            return
        self.time(q['ns'])
        if kind == 'READY':
            need(not self.ready and self.mode and not self.admission and
                 q['capacity'] == self.width and q['context'] == 262144,
                 'wrong READY')
            self.ready = q['ns']
            return
        if kind == 'DRAIN':
            need(not self.held and not self.pending and not self.slots and not self.queue and
                 not self.loader and len(self.report) == len(self.expected), 'early or unclean drain')
            self.drained = True
            return
        if kind == 'ACCEPT':
            self.accept(q)
            return
        t = self.held.get(q['id'])
        need(t is not None, 'orphan lifecycle event')
        if kind in ('LOAD', 'MOVE'):
            self.home(t, kind, q)
        need((t.gen, t.slot) == (q['gen'], q['slot']), 'misdirected slot event')
        if kind == 'READ':
            need(self.loader == t.key and t.lines and not t.reader and t.frontier < t.n and
                 q['done'] == min(t.n, t.frontier+128) and q['total'] == t.n, 'invalid reader frontier')
            t.frontier, t.read = q['done'], q['ns']
        elif kind == 'START':
            need(self.loader == t.key and t.reader and t.frontier == t.n and
                 q['prompt_ms'] == (q['ns'] - t.load)//1000000, 'incorrect reader completion')
            self.loader = None
            t.started = q['ns']
        elif kind == 'TOK':
            self.token(t, q)
        elif kind == 'END':
            self.end(t, q)
        need(q['count'] == t.count, 'incorrect commit count')

    def end(self, t, q):
        reason = q['reason']
        need(not self.ending or self.ending == (t.key, reason), 'misrouted terminal')
        need(reason in ('length', 'stop', 'cancelled') and
             (reason == t.expected.reason or (t.expected.reason == 'complete' and reason != 'cancelled')),
             'unexpected native termination')
        need(q['rounds'] == max(0, t.count-1) and q['first_ns'] == t.first and q['last_ns'] == t.last,
             'wrong end timing or round count')
        if t.lines:
            need(self.ending == (t.key, reason) and (t.count or t.cancel), 'missing native trace end')
            record = strict.read_trace(t.lines, prefill=True, cancelled=True)[f'ask-{t.key}']
            if t.expected.reference is not None:
                need(exact(record, t.expected.reference),
                     'serial target IDs, rank bits, diagnostics or reason diverged')
                t.parity = True
            if self.on_trace:
                self.on_trace(t.key, record)
            t.lines.clear()
        else:
            need(t.expected.reference is None and not t.count and not t.frontier and not t.started and
                 reason == 'cancelled', 'missing committed trace')
        self.ending = None
        if t.slot == 4:
            need(t.key in self.queue, 'queued cancellation without request')
            self.queue.remove(t.key)
        else:
            need(self.slots.get(t.slot) is t, 'end of unoccupied home')
            del self.slots[t.slot]
            if self.loader == t.key:
                self.loader = None
        del self.held[t.key]
        self.report[str(t.key)] = t.summary(q['ns'], reason, self.fixture)

    def trace(self, kind, q, line):
        case = q.pop('case')
        need(re.fullmatch('ask-[0-9]{12}', case), 'wrong trace identity')
        t = self.held.get(int(case[4:]))
        need(t is not None and t.load and len(t.lines) < t.expected.budget+352,
             'orphan or excessive private trace')
        if kind == 'BEGIN':
            need(not t.lines and self.loader == t.key and q == dict(input=t.fnv, prompt=t.n, context=262144,
                 budget=t.expected.budget, kv=8, drafts=0, reused=0, source='miss', cache='off',
                 reset=1, detail=1), 'incorrect native input or generation profile')
        else:
            need(t.lines, 'no trace begin')
        if kind == 'READER':
            need(self.loader == t.key and t.frontier == t.n and not t.reader and q['at'] == t.n,
                 'reader order')
            t.reader = True
            self.diag = [t.key, 'reader', 0]
        elif kind in ('TILE', 'SELECT'):
            need(self.diag and self.diag[:2] == [t.key, q['phase']], 'misplaced cache diagnostic')
            rank, offset = divmod(self.diag[2], 58)
            need(q['rank'] == rank and q['at'] == t.n-1 and
                 ((offset < 42 and kind == 'TILE' and q['layer'] == offset) or
                  (offset >= 42 and kind == 'SELECT' and q['layer'] == 41 and q['offset'] == 32*(offset-42))),
                 'wrong tile or selection order')
            self.diag[2] += 1
            if self.diag[2] == 174:
                self.diag = None
        elif kind == 'ROW':
            need(t.started and self.pending and self.pending[0][1] == t.key and q['at'] == t.n+t.count
                 and t.count < t.expected.budget, 'unexpected rank row')
            for k in strict.RANKS:
                bits, token = q[k]
                t.ranks.update(struct.pack('<II', int(bits, 16), token))
            self.row = (t.key, q['at'], q['id'])
            if not t.count:
                self.diag = [t.key, 'verify', 0]
        elif kind == 'PREFILL_CANCEL':
            need(not t.count and not t.cancel and
                 ((t.reader and q == dict(phase='recompute', at=t.n-1)) or
                  (not t.reader and 0 < t.frontier < t.n and q == dict(phase='reader', at=t.frontier))),
                 'wrong cancellation frontier')
            t.cancel = True
            self.due = (t.key, 'cancelled')
        elif kind == 'END':
            reason = q['reason']
            need(q['count'] == t.count and q['offered'] == q['taken'] == 0, 'invalid raw terminal')
            if reason == 'cancelled':
                need(t.count < t.expected.budget and not t.stop and (t.count > 0 or t.cancel),
                     'late or unmarked cancellation')
                if self.pending:
                    self.finish_row(t, False)
            else:
                need(self.due == (t.key, reason), 'false EOS or short generation')
            if self.due:
                need(self.due == (t.key, reason), 'terminal event reordered')
            self.due = None
            self.ending = (t.key, reason)
        t.lines.append(line)

    def feed(self, raw):
        need(type(raw) in (str, bytes), 'untypeable native record')
        if type(raw) is bytes:
            raw = raw.decode('utf-8')
        arena = any(k in raw for k in MATERIAL) or ('ROOM card ' in raw and ': weights ' not in raw)
        if not arena and not any(k in raw for k in ('HY41SLOT', 'HY41V2', 'PRIVATE_MODE', 'CPU_FIXTURE',
                                                     'address check:', 'STRIPED_RELEASE')):
            return
        need(raw.endswith('\n') and '\n' not in raw[:-1] and '\r' not in raw and len(raw) <= 1024
             and raw.isascii(), 'truncated or interleaved record')
        if arena:
            need(self.mode and not self.ready and self.admission and raw == self.admission.popleft(),
                 'invalid native arena, weights or ownership')
            return
        if raw.startswith(('CPU_FIXTURE', 'PRIVATE_MODE')):
            expected = MARKER if self.fixture else (
                f'PRIVATE_MODE slots={self.width} replicated={int(self.width == 2)} '
                'draft_loaded=1 speculation=0 serving=1\n')
            need(not self.mode and raw == expected, 'wrong private mode or fixture used as hardware')
            self.mode = True
            return
        if raw.startswith('STRIPED_RELEASE'):
            need(self.width == 4 and self.checked and not self.released and
                 raw == 'STRIPED_RELEASE count=36\n', 'wrong peer buffer release')
            self.released = 36
            return
        if raw.startswith('address check: of these '):
            walk = re.fullmatch(r'address check: of these ([1-9][0-9]{0,18}) @walk launches '
                                r'with 16 rows a sending group, 0 with 8, each as its arm asks\n', raw)
            need(self.checked and not self.walk and not self.released and walk and int(walk[1]) <= self.checked,
                 'invalid walk checks')
            self.walk = int(walk[1])
            return
        if raw.startswith('address check:'):
            checked = re.fullmatch(r'address check: ([1-9][0-9]{0,18}) launches PASS\n', raw)
            need(not self.fixture and self.drained and not self.checked and checked,
                 'invalid launch-address proof')
            self.checked = int(checked[1])
            return
        need(self.mode and not self.drained and
             (self.ready or raw.startswith('HY41SLOT READY ')), 'event outside active service')
        if self.diag:
            need(raw.startswith(('HY41V2 TILE ', 'HY41V2 SELECT ')), 'incomplete diagnostics')
        elif self.row:
            need(raw.startswith('HY41SLOT TOK '), 'missing committed response')
        elif self.due:
            need(raw.startswith('HY41V2 END '), 'missing terminal trace')
        elif self.ending:
            need(raw.startswith('HY41SLOT END '), 'missing terminal lifecycle')
        elif self.pending and self.pending[0][0] > 0:
            # The only pump inside a target pass follows STEP and precedes
            # commit(). Once the first row starts, events() drains one vector
            # without polling. A cancelled row can start with the prefill
            # marker or its terminal trace instead of a new token.
            need(raw.startswith(('HY41V2 ROW ', 'HY41V2 PREFILL_CANCEL ', 'HY41V2 END ')),
                 'asynchronous event inside a committed pass')
        elif self.epoch == 1 and self.loader and not self.held[self.loader].lines:
            # First load has no rest, no pending copy, and a clean slot zero.
            # Subsequent clears and waits can pump incoming commands.
            need(raw.startswith('HY41V2 BEGIN '), 'interleaved initial load')
        if raw.startswith('HY41V2 '):
            event, q = raw_event(raw)
            self.trace(event, q, raw)
        else:
            self.lifecycle(*parse_life(raw))

    def result(self):
        need(self.mode and self.ready and self.drained and
             (self.fixture or (self.checked and (self.width == 2 or self.released == 36))),
             'incomplete native lifecycle')
        for cohort in self.overlap:
            count = (cohort['steps']-1) * self.width
            elapsed = cohort['last_ns'] - cohort['first_ns']
            cohort.update(interval_tokens=count, elapsed_ns=elapsed,
                          aggregate_tps=count * 1e9/elapsed if elapsed and not self.fixture else None)
        return dict(native_ledger=True, cpu_fixture=self.fixture, certified=False, width=self.width,
                    ready_ns=self.ready, drain_ns=self.clock, checked_launches=self.checked,
                    released_peer_buffers=self.released, walk_checks=self.walk,
                    steps_by_width={str(k): v for k, v in self.steps.items()}, common_runs=self.overlap,
                    full_steps=sum(q['steps'] for q in self.overlap),
                    all_exact=all(q['exact_reference'] is True for q in self.report.values()),
                    distinct_prompts=len({q['prompt_sha256'] for q in self.report.values()}),
                    requests=self.report)


def read_ledger(lines, expected, width, *, allow_fixture=False, on_trace=None):
    """Report one drained service. Supply strict.parse_line-compatible serial references."""
    ledger = Ledger(expected, width, allow_fixture, on_trace)
    for index, line in enumerate(lines, 1):
        try:
            ledger.feed(line)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError(f'native ledger line {index}: {exc}') from exc
    return ledger.result()
