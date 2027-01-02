#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-check tagged native placement, address counts and supervision.

Accept only the separated stdout and authenticated supervisor stderr streams.
The caller owns HTTP, job and outer hardware/RAS verification.
"""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
SLOTS = HERE.parent
CAMPAIGN = SLOTS.parent/'campaign'
ROOT = Path('/srv/dev-bulk/builds/hy41/cert-1229-1229')
GUARD = 'ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6'
PINS = {
    CAMPAIGN/'telemetry.py': '6f13fdd91c986aa8096576080fc4bb3093b622a8daa35480f57327c28a294973',
    CAMPAIGN/'slots_receipt.py': 'b7f701f024679ace81c0fca0e69f6e52b37cabe0a09833fb16f2d61b891592f0',
    SLOTS/'batch_monitor.py': 'd9d852d3cc4759bd2357a6c1261ba8c742080a2f875cf6fdf763033e5aa38ac0',
    SLOTS/'stripe_results.py': 'c9259b8e9f51bd5d7130df97896c05aee393ab44aac5e124f65f371c1fd33d2d',
    SLOTS/'canary_stripes.py': '1b0e8f8f6aa7e54e5fc676ce8c242acbe8a7feeeccffb85a4cac1894b07d4b04',
    HERE/'ledger.py': 'cfcbe573013fdc8f26f075b87e795b35eadfbe89fcf92ef008a3b48d7f2a9d22'}
ROOMS = {2: ('cpu-room-v2c', '6edd4654784f92102826c3415b64ba234ca14cec469bd43cec2b79b787a22422'),
         4: ('stripes-room1', '35495ee8c64738bebf31ba9cfed6c30542f9711386e753b49186ea5d84dd8648')}
for file, digest in PINS.items():
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f'unreviewed admission source {file}')
sys.path[:0] = [str(HERE), str(CAMPAIGN)]
import ledger
import slots_receipt as receipt
import telemetry

monitor = receipt.probe.batch_monitor
attest = monitor.attest
need = ledger.need
need(attest.PAIRED_GUARD == GUARD, 'wrong paired observer')


def campaign(width):
    need(type(width) is int and width in (2, 4), 'invalid private width')
    variant = receipt.variant_for(f'slots{width}serving')
    modules = [receipt, monitor, ledger, telemetry]
    if width == 4:
        modules.extend([variant, variant.results])
    need(all(Path(module.__file__).resolve() in PINS for module in modules),
         'unexpected placement dependencies')
    return variant


def channel(text):
    if type(text) is bytes:
        text = text.decode('utf-8')
    need(type(text) is str and text.endswith('\n') and
         re.search(r'[\0\r\v\f\x1c-\x1e\x85\u2028\u2029]', text) is None,
         'missing line ending or invalid channel characters')
    return text


def lines(text, start=0):
    while start < len(text):
        end = text.index('\n', start)
        yield text[start:end]
        start = end+1


def room(root, width):
    name, pin = ROOMS[width]
    path = Path(root)/'slots'/name/'room.log'
    data = path.read_bytes()
    need(hashlib.sha256(data).hexdigest() == pin, 'changed canonical planner')
    native = [x for x in lines(channel(data)) if x.startswith(
        ('PRIVATE_MODE ', 'context ', 'striped context ', 'ROOM card ', 'BOUNDED_ROOM '))]
    need(len(native) == 6 and native[0] == (
        f'PRIVATE_MODE slots={width} replicated={int(width == 2)} '
        'draft_loaded=1 speculation=0 serving=0'), 'unknown planner profile')
    # No other field in the source planner changes for this child.
    native[0] = native[0][:-1]+'1'
    return native


def pulses(stderr):
    """Match the exact paired producer. No interpolated hardware samples."""
    need('HY41SLOT' not in stderr and 'CPU_FIXTURE' not in stderr and
         not any(s.lstrip().startswith(STAGES) for s in lines(stderr)), 'native markers on stderr')
    raw = stderr.encode()
    child = attest.child_diagnostics(raw)
    loaded = attest.raw_stock_modules(raw, raw)
    prefix = raw[:attest.NATIVE.search(raw).start()].decode('ascii')
    records = prefix.splitlines()
    need(records and records[0] == 'watcher trip 133 local stop 126', 'incorrect watcher stop values')
    launch = transition = None
    samples = []
    peak = [0, 0, 0]
    paused = False
    for line in records[1:-1]:
        need(not (samples and launch is None and samples[-1][2] and
                  not line.startswith('HY41CHILD ')), 'missing immediate child launch')
        if line.startswith('thermal '):
            need(transition is None, 'duplicate pause marker')
            transition = line
            continue
        if line.startswith('HY41CHILD '):
            m = attest.CHILD.fullmatch(line)
            need(transition is None and launch is None and samples and samples[-1][2] and m,
                 'unexpected launch')
            i, t, before, after, pid = map(int, m.groups())
            need(i == len(samples)-1 and t == samples[-1][0] and
                 samples[-1][1] <= before <= after <= t+500_000_000 and pid > 1, 'bad launch clock')
            launch = dict(sequence=i, sample_ns=t, before_ns=before, after_ns=after, pid=pid)
            continue
        match = attest.PULSE.fullmatch(line)
        need(match, 'unknown supervisor event')
        values = tuple(map(int, match.groups()))
        seq, t, end, h, j, v, action = values
        need(line == 'HY41PULSE '+' '.join(map(str, values)) and seq == len(samples) and
             0 < t and t+2_000_000 <= end < 2**63 and end-t <= 500_000_000 and
             0 < h < 72 and 0 < j < 81 and 0 < v < 126, 'bad heartbeat evidence')
        if samples:
            need(samples[-1][1] < t and end <= samples[-1][0]+750_000_000,
                 'overlap or coverage gap in heartbeat')
        actual = paused
        if h >= 68 or j >= 78 or v >= 122:
            actual = True
        elif h <= 64 and j <= 72 and v <= 116:
            actual = False
        marker = None if actual == paused else (
            f'thermal {"pause" if actual else "resume"} {t} {[h, j, v]}')
        need(int(actual) == action and transition == marker, 'heartbeat transition mismatch')
        paused = actual
        transition = None
        peak = list(map(max, peak, (h, j, v)))
        samples.append((t, end, h <= 56 and v <= 116 and not action))
    need(launch and launch['sequence']+1 < len(samples) and transition is None and
         records[-1] == f'peak HBM, junction, VrMem1 raw {peak}', 'missing heartbeat or peak')
    earliest = cadence(samples, launch)
    return dict(child_launch=launch, first_sample_ns=samples[0][0],
                first_active_ns=samples[launch['sequence']+1][1],
                last_ns=samples[-1][0], final_publication_ns=samples[-1][1],
                earliest_supervisor_exit_ns=earliest, peak=peak, pulse_count=len(samples),
                loaded_modules=loaded, child_diagnostics=child)


def cadence(samples, launch):
    """Paired Watch without stripe_watch. Interlock reads precede each sample.

    The supervisor loop starts at or after launch_after and before its
    pulse's sample. A late interlock read may shorten the next gap. Keep
    the conservative earliest possible loop clock used by batch_monitor.
    No terminal scan time is present in this stream. Export the lower bound
    so the caller can bind it to server.py's final hardware observation.
    """
    rounding = 2*math.ceil(math.ulp(samples[-1][1]/1e9)*1e9)
    cold = launch['sequence']
    for i in range(cold):
        need(samples[i+1][0] >= samples[i][1]+200_000_000 and
             samples[i][1] <= samples[0][0]+120_000_000_000+rounding,
             'missing cooldown wait or stale cooldown')
    earliest = launch['after_ns']
    for t, written, _ in samples[cold+1:]:
        need(t >= earliest, 'premature 150 ms supervisor iteration')
        earliest = max(earliest+150_000_000-rounding, written)
    return earliest


class Counts:
    """Address counter for the pinned raw arm and every active row mask."""
    def __init__(self, width):
        self.width = width
        self.last = ()
        self.rebound = self.scalar = self.merged = self.walk = self.reroute = 0
        self.steps = Counter()
        self.start = self.finish = 0

    def step(self, q):
        rows = [tuple(ledger.number(x) for x in row.split(':')) for row in q['rows'].split(',')]
        k = len(rows)
        need(0 < k <= self.width and k == q['count'] and all(len(row) == 4 and
             2048 <= row[3] <= 262142 for row in rows), 'invalid row geometry')
        binding = tuple(row[:3] for row in rows)
        need(self.finish <= q['begin_ns'] < q['end_ns'] < 2**63, 'step outside native clocks')
        self.start = self.start or q['begin_ns']
        self.finish = q['end_ns']
        self.steps[str(k)] += 1
        # bind() compares the complete ordered ticket array. A changed
        # mapping invalidates lists_k and k_seen on every rank.
        if self.last != binding:
            self.last = binding
            self.rebound += 1
            self.scalar += 3*597*k
            self.merged += 3*(79 if k == 1 else 445)
            self.walk += 0 if k == 1 else 3*41
        if self.width == 4:
            self.reroute += 3*12*(5*k+1)

    def verify(self, report):
        total = self.scalar+self.merged+self.reroute
        need(total > 0 and ledger.exact(report['steps_by_width'], dict(self.steps)) and
             ledger.exact(report['checked_launches'], total) and ledger.exact(report['walk_checks'], self.walk)
             and ledger.exact(report['released_peer_buffers'], 36 if self.width == 4 else 0),
             'incomplete checked launches, step accounting or release')
        footer = [f'address check: {total} launches PASS']
        if self.walk:
            footer += [f'address check: of these {self.walk} @walk launches '
                       'with 16 rows a sending group, 0 with 8, each as its arm asks']
        if self.width == 4:
            footer += ['STRIPED_RELEASE count=36']
        return footer, dict(fresh_bindings=self.rebound, scalar=self.scalar,
                            merged=self.merged, walk=self.walk, routed=self.reroute,
                            checked=total, first_step_ns=self.start, last_step_ns=self.finish)


def layout(markers, stderr, width, root):
    """Compare every setup marker with the CPU planner and the KFD allocator."""
    variant = campaign(width)
    cap = ledger.CAP[width]
    public = ledger.PUBLIC if width == 4 else 0
    local = cap-public
    text = ''.join(x+'\n' for x in markers)
    monitor.channels(text, stderr, width)
    base, slide, size = monitor.arena_start(text+stderr, local)
    reserved = [n+ledger.EXTRA[width] for n in ledger.SERIAL]
    spare = [local-n-209715200 for n in reserved]
    need(all(x >= 0 for x in spare), 'insufficient private reserve')
    if width == 4:
        need(local == variant.results.CAP-variant.results.PUBLIC and
             size == f'{local/2**30:.3f}' and tuple(reserved) == variant.results.LOCAL,
             'unrecognized striped local arena')
    else:
        slab = receipt.slab_capacity(text+stderr, reserved)
        need(slab['capacity_bytes'] == local and slab['spare_after_reserve'] == spare,
             'inconsistent replicated reserve')
    wanted = room(root, width)
    wanted += receipt.exchange_lines(base, local, variant)
    wanted += [f'START address {base}, context 262144, arena {size} GiB']
    ordered = list(ledger.startup(width))
    need(ordered[0] == wanted[5]+'\n', 'unexpected private room capacity')
    wanted += [s[:-1] for s in ordered[1:]]
    need(markers == wanted, 'wrong order, room, KFD exchange, kernarg rings or striped ownership')
    return dict(base=base, slide=slide, local_capacity=local, local_bytes=reserved,
                public_bytes_per_rank=public, aggregate_capacity_per_rank=cap,
                requested_gib=size, spare_after_reserve=spare, packed_bos=36 if width == 4 else 0,
                planner_sha256=ROOMS[width][1], cwsr_rounded_span=22*2**20)


SETUP = ('PRIVATE_', 'context ', 'striped context ', 'ROOM card ', 'BOUNDED_ROOM',
         '[vegajet::kfd]', 'START', 'STRIPED_', 'draft weights on ', 'ORDER of the weights:',
         'address check:')
STAGES = monitor.STAGE_TAGS
BAD = ('HY41PULSE', 'HY41CHILD', 'HY41NATIVE', 'HY41 hardware ', 'HY41 channel ',
       'watcher trip ', 'peak HBM, junction', 'thermal pause ', 'thermal resume ',
       'hsaco manifest', 'CPU_FIXTURE', 'HY41DECODE', 'HY41ROUND', 'OVERLAY', '--hy41-decode')


def launch_header(stdout, width):
    """Two copies of the grant bracket one exact server startup report."""
    _, n = json.JSONDecoder().raw_decode(stdout[:4096])
    block = stdout[:n+1]
    grant = receipt.strict_json(block)
    need(type(grant) is dict and set(grant) == {'job'} and type(grant['job']) is dict and
         block == json.dumps(grant, indent=2)+'\n', 'malformed outer reservation')
    job = grant['job']
    identity = job.get('id')
    start, changed = job.get('created'), job.get('changed')
    need(type(identity) is str and re.fullmatch('[a-f0-9]{32}', identity) and
         type(start) is int and type(changed) is int and 0 < start <= changed and
         ledger.exact(job, dict(id=identity, uid=os.getuid(), mask=7, state='reserved',
                               created=start, changed=changed, cards=[0, 1, 2],
                               power_cap=200, mclk_mhz=1140)), 'unsupported private reservation')
    end = stdout.find('\n', n+1, n+32768)
    line = stdout[n+1:end]
    need(end > n and line.startswith('HY41 live ') and stdout.startswith(block, end+1),
         'expected exact inner reservation after launch')
    record = receipt.strict_json(line[len('HY41 live '):])
    need(type(record) is dict and set(record) == {'job','command','host','initial','channels'}
         and record['job'] == identity and ledger.exact(record['channels'], 1) and
         record['host'] == 'ceaa1d3d0fc7d1a6da40b13afc23839905f6e32361e157d10435ed1d05445fc3' and
         line == 'HY41 live '+json.dumps(record), 'invalid server identity or extra launch claims')
    cmd = record['command']
    need(type(cmd) is list and len(cmd) == 19 and all(type(arg) is str for arg in cmd) and
         cmd[0] in ('/usr/bin/python3',str(Path('/usr/bin/python3').resolve()))
         and cmd[1:8] == ['-IB','/srv/dev-bulk/builds/hy41/prod/live/vegajet-run','serve','hy41',
                          '--model','/srv/ai/work/hy41-cert-1229-1229','--port'] and
         1024 <= ledger.number(cmd[8]) <= 65535 and
         cmd[9:] == ['--ctx','262144','--chats',str(width),'--slot-width',str(width),
                     '--stock','--trace-committed','2','--reset-far-padding'], 'wrong server command')
    initial = record['initial']
    need(type(initial) is dict and set(initial) == {'monotonic_ns','epoch','cards'} and
         type(initial['monotonic_ns']) is int and initial['monotonic_ns'] > 0 and
         type(initial['epoch']) is float and initial['epoch'] >= changed and telemetry.clean(initial),
         'unclean or ambiguous initial hardware')
    for frame in initial['cards']:
        need(set(frame) == {'uid','sclk','mclk','watts','mem_mC','junction_mC','errors'} and
             all(type(frame[k]) is int and frame[k] > 0 for k in ('sclk','mclk','mem_mC','junction_mC'))
             and type(frame['watts']) is float and 0 < frame['watts'] <= 200,
             'extra or malformed initial card fields')
    return dict(job=identity, grant=job, reserved=changed, initial_ns=initial['monotonic_ns'],
                body_at=end+1+len(block), port=int(cmd[8]))


def memory(line, index):
    keys = ('VmLck', 'VmPin', 'VmHWM', 'RssAnon')
    need(0 <= index < len(keys), 'extra process memory summary')
    key = keys[index]
    m = re.fullmatch(r'RAM '+key+r':\t *([0-9]{1,19}) kB', line)
    need(m and line == f'RAM {key}:\t{int(m[1]):8d} kB', 'illegal RAM record')


def projection(stdout, width, report, *, envelope=None):
    before = []
    after = []
    stages = []
    phase = 'early'
    ready = drained = stamp = 0
    accepting = shutdown = exited = False
    previous = None
    memory_rows = 0
    checks = Counts(width)
    for line in lines(stdout, envelope['body_at'] if envelope else 0):
        need(not exited and line and len(line) <= 1024 and line.isascii(),
             'extra or malformed native output')
        if envelope:
            if previous == 'READY':
                need(line == f'ready on http://127.0.0.1:{envelope["port"]}, context 262144, stock weights',
                     'missing or incorrect HTTP READY')
                accepting = True
                previous = 'HTTP'
                continue
            if line.startswith('HY41 shutdown'):
                need(accepting and previous == 'END' and
                     line == f'HY41 shutdown {envelope["job"]} requested',
                     'incorrect shutdown request')
                shutdown, accepting = True, False
                previous = 'shutdown'
                continue
            if previous == 'shutdown':
                need(line.startswith('HY41SLOT DRAIN '), 'unclean end after shutdown')
            if line == 'engine ended with 0':
                need(shutdown and drained and after and memory_rows in (0, 4), 'early engine exit')
                exited = True
                continue
            if line.startswith('RAM '):
                need(drained and after and after[-1].startswith('address check:'),
                     'misplaced process memory row')
                memory(line, memory_rows)
                memory_rows += 1
                continue
            if memory_rows:
                need(memory_rows == 4 and line == 'STRIPED_RELEASE count=36',
                     'misordered or incomplete process memory records')
        if phase == 'loading':
            need(line.startswith(STAGES), 'interleaved weight-loading checkpoint')
        if line.startswith('HY41V2 '):
            need(ready and not drained and (not envelope or accepting) and
                 not any(tag in line for tag in ('[vegajet::kfd]', 'START address', 'HY41SLOT')),
                 'raw trace outside native lifecycle')
            previous = 'trace'
            continue
        if line.startswith('HY41SLOT '):
            kind, q = ledger.parse_life(line+'\n')
            need(not drained and (ready or kind == 'READY'), 'event outside service')
            if envelope and kind != 'READY':
                need((kind == 'DRAIN' and shutdown) or (kind != 'DRAIN' and accepting),
                     'native request outside HTTP service')
            previous = kind
            if kind == 'STEP':
                need(q['begin_ns'] >= stamp, 'interleaved target clock')
                checks.step(q)
                stamp = q['end_ns']
            else:
                need(stamp <= q['ns'] < 2**63, 'event clock order')
                stamp = q['ns']
                if kind == 'READY':
                    need(not ready and stamp and q['capacity'] == width and
                         q['context'] == 262144, 'conflicting READY')
                    ready = stamp
                elif kind == 'DRAIN':
                    drained = stamp
            continue
        need(not any(tag in line for tag in BAD), 'mixed supervisor or nonstock evidence')
        need(line.startswith(SETUP + STAGES), 'unexpected engine output')
        if line.lstrip().startswith(STAGES) or 'STAGE ' in line or ': arena ' in line:
            if phase == 'early':
                # PRIVATE_MODE, context, 3 room charges, BOUNDED_ROOM,
                # exchange, 3 rings, native START, then any striped BOs.
                need(len(before) == (11 if width == 2 else 47) and line.startswith('STAGE '),
                     'missing startup before weight loading')
                phase = 'loading'
            need(not ready and phase == 'loading' and len(stages) < 24 and len(line) <= 1024,
                 'misplaced stage or arena checkpoint')
            stages.append(line)
            if line.startswith('ORDER of the weights:'):
                phase = 'loaded'
        if line.lstrip().startswith(SETUP) or any(t in line for t in
                ('START address', '[vegajet::kfd]', 'HY41SLOT', 'HY41V2', 'STRIPED_', 'PRIVATE_')):
            need(not ready or drained, 'initialization or release during service')
            need(phase != 'loading' or line.startswith('draft weights on '),
                 'unexpected initialization during weight load')
            target = after if drained else before
            need(len(target) < 70 and len(line) <= 1024, 'excessive lifecycle markers')
            target.append(line)
    need(not envelope or exited, 'missing normal engine exit')
    need(ready and drained and ledger.exact(report['ready_ns'], ready) and
         ledger.exact(report['drain_ns'], drained), 'wrong READY or DRAIN timestamp')
    footer, derived = checks.verify(report)
    need(after == footer, 'missing, reordered or duplicated native release evidence')
    need(phase == 'loaded', 'incomplete weight stage evidence')
    return before, derived, ''.join(s+'\n' for s in stages)


def verify_admission(stdout, stderr, width, report, *, root=ROOT):
    """Validate startup through release. Supply the actual read_ledger result.

    Compare supervisor.earliest_supervisor_exit_ns with the outer final
    sample. The consumer must also verify the launch and HTTP clocks.
    """
    campaign(width)
    need(type(report) is dict and report.get('native_ledger') is True and
         report.get('cpu_fixture') is False and report.get('certified') is False and
         ledger.exact(report.get('width'), width), 'unrecognized ledger')
    stdout, stderr = channel(stdout), channel(stderr)
    envelope = launch_header(stdout, width)
    before, calls, checkpoints = projection(stdout, width, report, envelope=envelope)
    startup = layout(before, stderr, width, root)
    supervisor = pulses(stderr)
    need(envelope['initial_ns'] <= supervisor['first_sample_ns'] <=
         supervisor['child_launch']['before_ns'] and
         supervisor['first_active_ns'] <= report['ready_ns'] <= calls['first_step_ns'] <
         calls['last_step_ns'] <= report['drain_ns'] <= supervisor['last_ns']+750_000_000,
         'missing native heartbeat coverage')
    available = report['ready_ns']-supervisor['child_launch']['before_ns']
    stage = monitor.stages(checkpoints, width, available)
    return dict(width=width, placement=startup, addresses=calls, supervisor=supervisor,
                stages=stage, server=envelope)
